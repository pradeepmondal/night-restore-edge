"""Unified evaluation & edge efficiency benchmarking (quality + latency + RAM/VRAM + size).

Evaluates any combination of:
- Bicubic 4x baseline
- Zero-Shot Pretrained RealESRGAN_x4plus (PyTorch)
- Fine-Tuned PyTorch checkpoints (L1, L1 + SSIM, etc.)
- Edge-exported ONNX Runtime models (FP32, FP16, Static INT8)

Outputs JSON metrics and ready-to-paste Markdown tables for README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
import psutil
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.config import ModelConfig, load_config
from src.dataset import PairedNightDataset
from src.metrics import LPIPSMetric, compute_psnr, compute_ssim, tensor_to_uint8_rgb
from src.model import build_model, download_pretrained_weights, load_checkpoint
from src.train import select_device


class Restorer(Protocol):
    """Common inference interface shared by Bicubic, PyTorch, and ONNX Runtime backends."""

    name: str
    backend: str
    device_label: str
    model_size_mb: float

    def restore(self, lr_tensor: torch.Tensor) -> torch.Tensor:
        """Restore `[1, 3, H, W]` float32 tensor in `[0, 1]` -> `[1, 3, 4H, 4W]` in `[0, 1]`."""
        ...

    def sync(self) -> None:
        """Synchronize asynchronous device execution before stopping latency timers."""
        ...


def compute_artifact_size_mb(path: str | Path | None) -> float:
    """Return file size in MB (including external `.onnx.data` tensor files when present)."""
    if path is None:
        return 0.0
    file_path = Path(path)
    if not file_path.is_file():
        return 0.0
    total_bytes = file_path.stat().st_size
    ext_data = Path(f"{file_path}.data")
    if ext_data.is_file():
        total_bytes += ext_data.stat().st_size
    return total_bytes / (1024.0 * 1024.0)


class BicubicRestorer:
    """Non-ML 4x bicubic upsampling reference baseline."""

    def __init__(self, scale: int = 4, name: str = "Bicubic (4x)") -> None:
        self.scale = scale
        self.name = name
        self.backend = "bicubic"
        self.device_label = "cpu"
        self.model_size_mb = 0.0

    def restore(self, lr_tensor: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            lr_tensor, scale_factor=self.scale, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)

    def sync(self) -> None:
        return None


class PyTorchRestorer:
    """PyTorch FP32/FP16 RRDBNet runner for Zero-Shot and Fine-Tuned evaluation."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        *,
        name: str,
        weights_path: str | Path | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.name = name
        self.backend = "pytorch"
        self.device_label = str(device)
        self.model_size_mb = compute_artifact_size_mb(weights_path)

    @torch.no_grad()
    def restore(self, lr_tensor: torch.Tensor) -> torch.Tensor:
        out = self.model(lr_tensor.to(self.device))
        return out.clamp(0.0, 1.0).cpu()

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()


class OnnxRestorer:
    """ONNX Runtime runner supporting FP32, FP16, and Static INT8 exported graphs."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        name: str | None = None,
        providers: list[str] | None = None,
    ) -> None:
        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")

        self.name = name or path.stem
        self.backend = "onnx"
        self.model_size_mb = compute_artifact_size_mb(path)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        chosen_providers = providers or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(path), sess_options=sess_options, providers=chosen_providers
        )
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.output_name = self.session.get_outputs()[0].name
        self.input_dtype = np.float16 if "float16" in self.input_meta.type else np.float32
        active = self.session.get_providers()
        self.device_label = active[0] if active else "CPUExecutionProvider"

    def restore(self, lr_tensor: torch.Tensor) -> torch.Tensor:
        inp = lr_tensor.detach().cpu().numpy().astype(self.input_dtype, copy=False)
        out = self.session.run([self.output_name], {self.input_name: inp})[0]
        return torch.from_numpy(out.astype(np.float32, copy=False)).clamp(0.0, 1.0)

    def sync(self) -> None:
        return None


@dataclass
class EvalResult:
    """Quality and edge efficiency benchmark metrics for one model variant."""

    name: str
    backend: str
    device: str
    num_images: int
    psnr_rgb: float
    psnr_gray: float
    ssim: float
    lpips: float | None
    latency_ms_mean: float
    latency_ms_p95: float
    peak_ram_mb: float
    peak_vram_mb: float | None
    model_size_mb: float


def evaluate_restorer(
    restorer: Restorer,
    dataset: PairedNightDataset,
    *,
    lpips_metric: LPIPSMetric | None = None,
    warmup_runs: int = 2,
) -> EvalResult:
    """Benchmark quality (PSNR, SSIM, LPIPS) and efficiency (latency, RAM/VRAM, size)."""
    if len(dataset) == 0:
        raise ValueError("Evaluation dataset is empty.")

    # Warmup passes prevent one-time JIT/CUDA/ORT initialization from skewing latency
    sample_lr, _, _ = dataset[0]
    sample_lr_batch = sample_lr.unsqueeze(0)
    for _ in range(min(warmup_runs, len(dataset))):
        _ = restorer.restore(sample_lr_batch)
        restorer.sync()

    process = psutil.Process(os.getpid())
    peak_ram_mb = process.memory_info().rss / (1024.0 * 1024.0)

    track_vram = restorer.backend == "pytorch" and "cuda" in restorer.device_label
    if track_vram and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    psnr_rgb_list: list[float] = []
    psnr_gray_list: list[float] = []
    ssim_list: list[float] = []
    lpips_list: list[float] = []
    latencies_ms: list[float] = []

    for idx in tqdm(range(len(dataset)), desc=f"Eval [{restorer.name}]", leave=False):
        lr_tensor, hr_tensor, _ = dataset[idx]
        lr_batch = lr_tensor.unsqueeze(0)

        restorer.sync()
        t0 = time.perf_counter()
        pred = restorer.restore(lr_batch)
        restorer.sync()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        rss_mb = process.memory_info().rss / (1024.0 * 1024.0)
        if rss_mb > peak_ram_mb:
            peak_ram_mb = rss_mb

        pred_u8 = tensor_to_uint8_rgb(pred)
        hr_u8 = tensor_to_uint8_rgb(hr_tensor)

        psnr_rgb_list.append(compute_psnr(pred_u8, hr_u8, grayscale=False))
        psnr_gray_list.append(compute_psnr(pred_u8, hr_u8, grayscale=True))
        ssim_list.append(compute_ssim(pred_u8, hr_u8))

        if lpips_metric is not None:
            lpips_list.append(lpips_metric.compute(pred, hr_tensor))

    peak_vram_mb: float | None = None
    if track_vram and torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    return EvalResult(
        name=restorer.name,
        backend=restorer.backend,
        device=restorer.device_label,
        num_images=len(dataset),
        psnr_rgb=float(np.mean(psnr_rgb_list)),
        psnr_gray=float(np.mean(psnr_gray_list)),
        ssim=float(np.mean(ssim_list)),
        lpips=float(np.mean(lpips_list)) if lpips_list else None,
        latency_ms_mean=float(np.mean(latencies_ms)),
        latency_ms_p95=float(np.percentile(latencies_ms, 95)),
        peak_ram_mb=float(peak_ram_mb),
        peak_vram_mb=peak_vram_mb,
        model_size_mb=float(restorer.model_size_mb),
    )


def format_results_markdown(results: list[EvalResult], *, reference_name: str | None = None) -> str:
    """Render Baseline/Ablation and Edge/Efficiency Markdown tables ready for README.md."""
    ref = next((r for r in results if r.name == reference_name), results[0] if results else None)

    quality_lines = [
        "### Quality & Ablation Table",
        "",
        "| Model | PSNR RGB (dB) ↑ | PSNR Gray (dB) ↑ | SSIM ↑ | LPIPS ↓ | ΔPSNR RGB |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lpips_str = f"{r.lpips:.4f}" if r.lpips is not None else "—"
        delta_str = f"{r.psnr_rgb - ref.psnr_rgb:+.2f} dB" if ref is not None else "—"
        quality_lines.append(
            f"| {r.name} | {r.psnr_rgb:.2f} | {r.psnr_gray:.2f} | "
            f"{r.ssim:.4f} | {lpips_str} | {delta_str} |"
        )

    edge_lines = [
        "",
        "### Edge / Efficiency Benchmark Table",
        "",
        (
            "| Model | Backend / Device | Size (MB) ↓ | Latency Mean (ms) ↓ "
            "| Latency P95 (ms) ↓ | Peak RAM (MB) ↓ | Peak VRAM (MB) ↓ |"
        ),
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        vram_str = f"{r.peak_vram_mb:.1f}" if r.peak_vram_mb is not None else "—"
        edge_lines.append(
            f"| {r.name} | `{r.backend}` ({r.device}) | {r.model_size_mb:.2f} | "
            f"{r.latency_ms_mean:.1f} | {r.latency_ms_p95:.1f} | "
            f"{r.peak_ram_mb:.1f} | {vram_str} |"
        )

    return "\n".join(quality_lines + edge_lines)


def _build_restorer_from_spec(spec: str, model_cfg: ModelConfig, device: torch.device) -> Restorer:
    """Parse `--model name:backend[:path]` specifications for flexible CLI benchmarking."""
    parts = spec.split(":", maxsplit=2)
    if len(parts) < 2:
        raise ValueError(
            f"Invalid --model spec '{spec}'. Expected 'name:backend' or 'name:backend:path'."
        )
    name, backend = parts[0], parts[1].lower()
    path = parts[2] if len(parts) == 3 else None

    if backend == "bicubic":
        return BicubicRestorer(scale=model_cfg.scale, name=name)
    if backend == "zeroshot":
        weights = download_pretrained_weights(model_cfg.pretrained_url, model_cfg.pretrained_path)
        model = build_model(model_cfg)
        load_checkpoint(model, weights, device=device, strict=True)
        return PyTorchRestorer(model, device, name=name, weights_path=weights)
    if backend == "pytorch":
        if not path:
            raise ValueError(f"PyTorch spec '{spec}' requires a checkpoint path.")
        model = build_model(model_cfg)
        load_checkpoint(model, path, device=device, strict=True)
        return PyTorchRestorer(model, device, name=name, weights_path=path)
    if backend == "onnx":
        if not path:
            raise ValueError(f"ONNX spec '{spec}' requires an .onnx file path.")
        return OnnxRestorer(path, name=name)

    raise ValueError(
        f"Unsupported backend '{backend}'; choose bicubic | zeroshot | pytorch | onnx."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate quality (PSNR/SSIM/LPIPS) and edge efficiency across models."
    )
    parser.add_argument("--config", type=str, default="configs/baseline_l1.yaml")
    parser.add_argument("--val-lr-dir", type=str, default=None)
    parser.add_argument("--val-hr-dir", type=str, default=None)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help=(
            "Repeatable model spec: 'Label:backend[:path]'. "
            "Examples: 'Bicubic:bicubic', 'Zero-Shot RealESRGAN:zeroshot', "
            "'Fine-Tuned (L1):pytorch:outputs/baseline_l1/best_model.pth', "
            "'ONNX INT8:onnx:weights/rrdbnet_int8.onnx'."
        ),
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu.")
    parser.add_argument(
        "--max-images", type=int, default=None, help="Limit validation image count."
    )
    parser.add_argument("--skip-lpips", action="store_true", help="Skip LPIPS computation.")
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--reference-name", type=str, default=None)
    parser.add_argument("--output-json", type=str, default="outputs/eval_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = select_device(args.device)

    val_lr_dir = args.val_lr_dir or cfg.data.val_lr_dir
    val_hr_dir = args.val_hr_dir or cfg.data.val_hr_dir
    dataset = PairedNightDataset(
        lr_dir=val_lr_dir,
        hr_dir=val_hr_dir,
        scale=cfg.data.scale,
        crop_mode="full",
        augment=False,
        max_images=args.max_images,
    )

    lpips_metric = None if args.skip_lpips else LPIPSMetric(net="alex", device=device)

    results: list[EvalResult] = []
    for spec in args.model:
        restorer = _build_restorer_from_spec(spec, cfg.model, device)
        results.append(
            evaluate_restorer(
                restorer,
                dataset,
                lpips_metric=lpips_metric,
                warmup_runs=args.warmup_runs,
            )
        )

    markdown = format_results_markdown(results, reference_name=args.reference_name)
    print("\n" + markdown + "\n")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"Saved detailed JSON benchmark results to {out_path}")


if __name__ == "__main__":
    main()
