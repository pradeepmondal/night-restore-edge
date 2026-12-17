"""Image restoration quality metrics (PSNR, SSIM, LPIPS) and differentiable losses."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity as skimage_ssim


def tensor_to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Convert a `[C, H, W]` or `[1, C, H, W]` float tensor in `[0, 1]` to `H×W×3` uint8."""
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got shape {tuple(tensor.shape)}")
        tensor = tensor.squeeze(0)
    clamped = tensor.detach().clamp(0.0, 1.0).cpu().numpy()
    hwc = np.transpose(clamped, (1, 2, 0))
    return (hwc * 255.0).round().astype(np.uint8)


def _align_spatial(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    min_h = min(pred.shape[0], target.shape[0])
    min_w = min(pred.shape[1], target.shape[1])
    return pred[:min_h, :min_w], target[:min_h, :min_w]


def compute_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    grayscale: bool = False,
    max_val: float = 255.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB, higher is better).

    Expects `H×W×3` (or `H×W`) arrays in `[0, max_val]`. Setting `grayscale=True` converts
    RGB uint8 arrays using PIL `convert('L')` so scores match the Kaggle notebook benchmark.
    """
    pred_arr, target_arr = _align_spatial(pred, target)
    if grayscale and pred_arr.ndim == 3:
        pred_arr = np.array(Image.fromarray(pred_arr.astype(np.uint8)).convert("L"))
        target_arr = np.array(Image.fromarray(target_arr.astype(np.uint8)).convert("L"))

    mse = float(np.mean((pred_arr.astype(np.float64) - target_arr.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((max_val**2) / mse)


def compute_ssim(pred: np.ndarray, target: np.ndarray, *, data_range: float = 255.0) -> float:
    """Compute Structural Similarity Index (0..1, higher is better) on RGB images."""
    pred_arr, target_arr = _align_spatial(pred, target)
    min_dim = min(pred_arr.shape[0], pred_arr.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    if win_size < 3:
        raise ValueError(f"Image too small for SSIM: shape={pred_arr.shape}")

    channel_axis = -1 if pred_arr.ndim == 3 else None
    score = skimage_ssim(
        pred_arr.astype(np.float64),
        target_arr.astype(np.float64),
        data_range=data_range,
        channel_axis=channel_axis,
        win_size=win_size,
    )
    return float(score)


class LPIPSMetric:
    """Lazy-initialized Learned Perceptual Image Patch Similarity (lower is better).

    Expects `[0, 1]` float tensors and internally rescales them to `[-1, 1]` as required
    by the `lpips` package. Accepts an injectable `model` for fast offline unit tests.
    """

    def __init__(
        self,
        net: str = "alex",
        device: torch.device | str = "cpu",
        model: nn.Module | None = None,
    ) -> None:
        self.net = net
        self.device = torch.device(device)
        self._model: Any = model

    def _get_model(self) -> Any:
        if self._model is None:
            import lpips

            self._model = lpips.LPIPS(net=self.net).to(self.device)
            self._model.eval()
        return self._model

    @torch.no_grad()
    def compute(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Compute mean LPIPS distance for `[B, 3, H, W]` or `[3, H, W]` tensors in `[0, 1]`."""
        if pred.ndim == 3:
            pred = pred.unsqueeze(0)
        if target.ndim == 3:
            target = target.unsqueeze(0)

        min_h = min(pred.shape[-2], target.shape[-2])
        min_w = min(pred.shape[-1], target.shape[-1])
        pred_scaled = pred[..., :min_h, :min_w].clamp(0.0, 1.0).to(self.device) * 2.0 - 1.0
        target_scaled = target[..., :min_h, :min_w].clamp(0.0, 1.0).to(self.device) * 2.0 - 1.0

        dist = self._get_model()(pred_scaled, target_scaled)
        return float(dist.mean().item())


def _gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    gauss_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    gauss_2d = gauss_1d[:, None] @ gauss_1d[None, :]
    return gauss_2d.expand(channels, 1, window_size, window_size).contiguous()


def differentiable_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Differentiable PyTorch SSIM over `[B, C, H, W]` tensors in `[0, 1]` for training."""
    channels = pred.shape[1]
    effective_win = min(window_size, pred.shape[-2], pred.shape[-1])
    if effective_win % 2 == 0:
        effective_win = max(1, effective_win - 1)

    window = _gaussian_window(effective_win, sigma, channels).to(
        device=pred.device, dtype=pred.dtype
    )
    pad = effective_win // 2

    mu_x = F.conv2d(pred, window, padding=pad, groups=channels)
    mu_y = F.conv2d(target, window, padding=pad, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = (F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu_x_sq).clamp(
        min=0.0
    )
    sigma_y_sq = (F.conv2d(target * target, window, padding=pad, groups=channels) - mu_y_sq).clamp(
        min=0.0
    )
    sigma_xy = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu_xy

    c1 = 0.01**2
    c2 = 0.03**2

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return (num / den).mean()


class RestorationLoss(nn.Module):
    """Configurable weighted L1 + (1 - SSIM) loss for controlled ablation studies."""

    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 0.0) -> None:
        super().__init__()
        if l1_weight < 0.0 or ssim_weight < 0.0:
            raise ValueError("Loss weights must be non-negative.")
        if l1_weight == 0.0 and ssim_weight == 0.0:
            raise ValueError("At least one loss weight must be > 0.")

        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
        if self.l1_weight > 0.0:
            loss = loss + self.l1_weight * self.l1(pred, target)
        if self.ssim_weight > 0.0:
            ssim_val = differentiable_ssim(pred.clamp(0.0, 1.0), target.clamp(0.0, 1.0))
            loss = loss + self.ssim_weight * (1.0 - ssim_val)
        return loss
