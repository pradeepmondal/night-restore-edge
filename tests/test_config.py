"""Unit tests for YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ExperimentConfig, load_config, save_config

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_load_baseline_and_ablation_configs() -> None:
    baseline = load_config(CONFIGS_DIR / "baseline_l1.yaml")
    ablation = load_config(CONFIGS_DIR / "ablation_l1_ssim.yaml")

    assert baseline.model.num_block == 23
    assert baseline.loss.l1_weight == 1.0
    assert baseline.loss.ssim_weight == 0.0

    # Controlled ablation: only loss weights, output_dir, and run_name should differ
    assert ablation.loss.l1_weight == 0.85
    assert ablation.loss.ssim_weight == 0.15
    assert ablation.train.lr == baseline.train.lr
    assert ablation.train.epochs == baseline.train.epochs
    assert ablation.train.seed == baseline.train.seed


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    cfg.train.epochs = 5
    out_file = tmp_path / "exp.yaml"

    save_config(cfg, out_file)
    reloaded = load_config(out_file)
    assert reloaded == cfg


def test_rejects_unknown_keys(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("train:\n  epocs: 10\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(bad_yaml)


def test_rejects_scale_mismatch(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "mismatch.yaml"
    bad_yaml.write_text("data:\n  scale: 2\nmodel:\n  scale: 4\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Scale mismatch"):
        load_config(bad_yaml)
