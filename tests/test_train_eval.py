"""CPU-only unit tests for training and evaluation pipelines using tiny dummy data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.config import ExperimentConfig
from src.dataset import PairedNightDataset
from src.eval import (
    BicubicRestorer,
    PyTorchRestorer,
    evaluate_restorer,
    format_results_markdown,
)
from src.metrics import LPIPSMetric
from src.model import build_model
from src.train import apply_data_dir_override, train


def _make_tiny_dataset_tree(root: Path, count: int = 2) -> Path:
    rng = np.random.default_rng(7)
    splits = [
        ("train/train", "train/gt"),
        ("val/val", "val/gt"),
    ]
    for lr_rel, hr_rel in splits:
        lr_dir = root / lr_rel
        hr_dir = root / hr_rel
        lr_dir.mkdir(parents=True, exist_ok=True)
        hr_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            lr_arr = rng.integers(10, 60, size=(16, 16, 3), dtype=np.uint8)
            hr_arr = rng.integers(10, 60, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(lr_arr).save(lr_dir / f"sample_{i:02d}.png")
            Image.fromarray(hr_arr).save(hr_dir / f"sample_{i:02d}.png")
    return root


class _DummyLPIPS(nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - y).mean(dim=(1, 2, 3), keepdim=True)


@pytest.mark.parametrize("ssim_weight", [0.0, 0.15])
def test_train_smoke_cpu_both_losses(tmp_path: Path, ssim_weight: float) -> None:
    data_root = _make_tiny_dataset_tree(tmp_path / "data", count=2)
    out_dir = tmp_path / f"out_ssim_{ssim_weight}"

    cfg = ExperimentConfig()
    apply_data_dir_override(cfg, data_root)
    cfg.data.patch_size = 16
    cfg.data.num_workers = 0
    cfg.model.num_feat = 8
    cfg.model.num_block = 1
    cfg.model.num_grow_ch = 4
    cfg.loss.l1_weight = 1.0 - ssim_weight
    cfg.loss.ssim_weight = ssim_weight
    cfg.train.epochs = 1
    cfg.train.batch_size = 2
    cfg.train.amp = False
    cfg.train.output_dir = str(out_dir)
    cfg.wandb.enabled = False
    cfg.hub.enabled = False

    summary = train(cfg, device_name="cpu", from_scratch=True)

    assert summary["best_epoch"] == 1
    assert np.isfinite(summary["best_psnr_rgb"])
    assert np.isfinite(summary["best_psnr_gray"])
    assert (out_dir / "best_model.pth").is_file()
    assert (out_dir / "config_snapshot.yaml").is_file()
    assert (out_dir / "training_history.json").is_file()


def test_eval_bicubic_and_pytorch_and_markdown_table(tmp_path: Path) -> None:
    data_root = _make_tiny_dataset_tree(tmp_path / "data", count=2)
    val_ds = PairedNightDataset(
        lr_dir=data_root / "val" / "val",
        hr_dir=data_root / "val" / "gt",
        scale=4,
        crop_mode="full",
        augment=False,
    )

    cfg = ExperimentConfig()
    cfg.model.num_feat = 8
    cfg.model.num_block = 1
    cfg.model.num_grow_ch = 4
    tiny_model = build_model(cfg.model)
    ckpt = tmp_path / "tiny.pth"
    torch.save(tiny_model.state_dict(), ckpt)

    lpips_mock = LPIPSMetric(model=_DummyLPIPS())
    bicubic_res = evaluate_restorer(
        BicubicRestorer(scale=4), val_ds, lpips_metric=lpips_mock, warmup_runs=1
    )
    pt_res = evaluate_restorer(
        PyTorchRestorer(tiny_model, torch.device("cpu"), name="Tiny RRDBNet", weights_path=ckpt),
        val_ds,
        lpips_metric=lpips_mock,
        warmup_runs=1,
    )

    assert bicubic_res.model_size_mb == 0.0
    assert pt_res.model_size_mb > 0.0
    assert pt_res.latency_ms_mean > 0.0
    assert pt_res.peak_ram_mb > 0.0
    assert pt_res.lpips is not None and pt_res.lpips >= 0.0

    table = format_results_markdown([bicubic_res, pt_res], reference_name="Tiny RRDBNet")
    assert "Quality & Ablation Table" in table
    assert "Edge / Efficiency Benchmark Table" in table
    assert "Tiny RRDBNet" in table
    assert "+0.00 dB" in table
