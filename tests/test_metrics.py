"""Unit tests for PSNR, SSIM, LPIPS wrapper, and differentiable RestorationLoss."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.metrics import (
    LPIPSMetric,
    RestorationLoss,
    compute_psnr,
    compute_ssim,
    differentiable_ssim,
    tensor_to_uint8_rgb,
)


def test_psnr_and_ssim_identical_vs_noisy() -> None:
    rng = np.random.default_rng(42)
    clean = rng.integers(15, 65, size=(64, 64, 3), dtype=np.uint8)
    noisy = np.clip(clean.astype(np.int16) + rng.integers(-8, 9, size=clean.shape), 0, 255).astype(
        np.uint8
    )

    assert math.isinf(compute_psnr(clean, clean))
    assert math.isinf(compute_psnr(clean, clean, grayscale=True))
    assert compute_ssim(clean, clean) == pytest.approx(1.0, abs=1e-6)

    rgb_psnr = compute_psnr(noisy, clean, grayscale=False)
    gray_psnr = compute_psnr(noisy, clean, grayscale=True)
    ssim_val = compute_ssim(noisy, clean)
    assert 20.0 < rgb_psnr < 50.0
    assert 20.0 < gray_psnr < 55.0
    assert 0.0 < ssim_val < 1.0


def test_lpips_wrapper_scales_inputs_to_minus_one_plus_one() -> None:
    recorded_bounds: list[tuple[float, float]] = []

    class DummyLPIPS(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            recorded_bounds.append((float(x.min().item()), float(x.max().item())))
            return torch.abs(x - y).mean(dim=(1, 2, 3), keepdim=True)

    metric = LPIPSMetric(model=DummyLPIPS())
    pred = torch.zeros(3, 32, 32)
    target = torch.ones(3, 32, 32)

    score = metric.compute(pred, target)
    assert recorded_bounds == [(-1.0, -1.0)]
    assert score == pytest.approx(2.0, abs=1e-5)


def test_restoration_loss_l1_and_ssim_backprop() -> None:
    pred = torch.rand(2, 3, 32, 32, requires_grad=True)
    target = torch.rand(2, 3, 32, 32)

    criterion = RestorationLoss(l1_weight=0.85, ssim_weight=0.15)
    loss = criterion(pred, target)
    assert loss.item() > 0.0

    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()

    # Identical tensors should have SSIM == 1.0 and 0 loss
    zero_loss = criterion(target, target)
    assert zero_loss.item() == pytest.approx(0.0, abs=1e-5)
    assert differentiable_ssim(target, target).item() == pytest.approx(1.0, abs=1e-5)


def test_tensor_to_uint8_rgb_clamps_out_of_range() -> None:
    t = torch.tensor([[[-0.5, 0.5], [1.5, 0.0]]]).repeat(3, 1, 1)
    arr = tensor_to_uint8_rgb(t)
    assert arr.dtype == np.uint8
    assert arr.shape == (2, 2, 3)
    assert arr[0, 0, 0] == 0
    assert arr[1, 0, 0] == 255
