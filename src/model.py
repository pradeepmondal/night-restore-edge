"""Pure PyTorch RRDBNet architecture and safe checkpoint utilities.

Drop-in, dependency-free implementation of Real-ESRGAN's RRDBNet (no `basicsr` or
`torchvision.transforms.functional_tensor` monkey-patches required). Parameter names
match `RealESRGAN_x4plus.pth` (`params_ema`) so pretrained weights load with `strict=True`.
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from src.config import ModelConfig


class ResidualDenseBlock(nn.Module):
    """5-layer Residual Dense Block (RDB) with local feature fusion and residual scaling."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in (self.conv1, self.conv2, self.conv3, self.conv4, self.conv5):
            nn.init.kaiming_normal_(module.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
            module.weight.data *= 0.1
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        # Empirically scaled residual (0.2) stabilizes deep ESRGAN/RRDB training without BatchNorm
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block stacking three ResidualDenseBlocks."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Residual-in-Residual Dense Network (ESRGAN / Real-ESRGAN generator).

    Default configuration (`num_feat=64, num_block=23, num_grow_ch=32, scale=4`) has
    16,697,987 parameters and matches `RealESRGAN_x4plus.pth` exactly.
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ) -> None:
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError(f"Unsupported scale={scale}; expected one of (1, 2, 4).")

        self.scale = scale
        if scale == 2:
            num_in_ch *= 4
        elif scale == 1:
            num_in_ch *= 16

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(
            *[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Two sequential 2x nearest-neighbor + conv upsampling stages (4x total)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = F.pixel_unshuffle(x, downscale_factor=2)
        elif self.scale == 1:
            feat = F.pixel_unshuffle(x, downscale_factor=4)
        else:
            feat = x

        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        # 2x -> 4x upsampling (nearest interpolation + conv avoids transposed-conv checkerboard)
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def build_model(cfg: ModelConfig) -> RRDBNet:
    """Construct an RRDBNet instance from a typed ModelConfig."""
    return RRDBNet(
        num_in_ch=cfg.num_in_ch,
        num_out_ch=cfg.num_out_ch,
        scale=cfg.scale,
        num_feat=cfg.num_feat,
        num_block=cfg.num_block,
        num_grow_ch=cfg.num_grow_ch,
    )


def count_parameters(model: nn.Module) -> int:
    """Return total number of model parameters."""
    return sum(p.numel() for p in model.parameters())


def download_pretrained_weights(url: str, dest_path: str | Path) -> Path:
    """Download pretrained weights atomically if not already present on disk."""
    target = Path(dest_path)
    if target.is_file():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url) as response, tmp_path.open("wb") as out_file:
            shutil.copyfileobj(response, out_file)
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def extract_state_dict(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Extract tensor state_dict from common PyTorch/Real-ESRGAN checkpoint wrappers."""
    for key in ("params_ema", "params", "model_state_dict", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    return checkpoint


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Safely load weights into `model` using `weights_only=True`."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    checkpoint = torch.load(ckpt_file, map_location=device, weights_only=True)
    state_dict = extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=strict)
    return model


def download_from_hub(
    repo_id: str,
    filename: str,
    local_dir: str | Path = "weights",
    revision: str | None = None,
) -> Path:
    """Fetch a model file (`.pth` or `.onnx`) from Hugging Face Hub into `local_dir`."""
    dest = Path(local_dir)
    dest.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest),
        revision=revision,
    )
    return Path(downloaded)
