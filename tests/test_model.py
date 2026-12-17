"""Unit tests for pure PyTorch RRDBNet architecture and checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import ModelConfig
from src.model import RRDBNet, build_model, count_parameters, load_checkpoint


def test_default_rrdbnet_matches_realesrgan_x4plus_param_count() -> None:
    """Exact parameter count confirms 1:1 architectural fidelity with RealESRGAN_x4plus."""
    model = build_model(ModelConfig())
    assert count_parameters(model) == 16_697_987


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_tiny_rrdbnet_output_shapes(scale: int) -> None:
    model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=scale, num_feat=8, num_block=1, num_grow_ch=4)
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 16 * scale, 16 * scale)


@pytest.mark.parametrize("wrapper_key", [None, "params_ema", "params", "model_state_dict"])
def test_load_checkpoint_variants(tmp_path: Path, wrapper_key: str | None) -> None:
    src_model = RRDBNet(num_feat=8, num_block=1, num_grow_ch=4, scale=4)
    ckpt_path = tmp_path / "tiny_ckpt.pth"
    payload = (
        src_model.state_dict() if wrapper_key is None else {wrapper_key: src_model.state_dict()}
    )
    torch.save(payload, ckpt_path)

    dst_model = RRDBNet(num_feat=8, num_block=1, num_grow_ch=4, scale=4)
    load_checkpoint(dst_model, ckpt_path, device="cpu", strict=True)

    x = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        assert torch.allclose(src_model(x), dst_model(x))


def test_invalid_scale_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported scale"):
        RRDBNet(scale=3)
