"""Paired low-light denoising & 4x super-resolution dataset utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)


def list_image_files(directory: str | Path) -> list[Path]:
    """Return sorted image file paths inside `directory`, ignoring dotfiles/non-images."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Image directory not found: {dir_path}")

    files = sorted(
        p
        for p in dir_path.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported image files found in: {dir_path}")
    return files


class PairedNightDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Dataset of aligned (LR, HR) dark night-scene image pairs.

    Supports two clean modes:
    - `crop_mode="random"` (training): extracts aligned random LR/HR patches and applies
      optional dihedral geometric augmentations (flips + 90-degree rotations).
    - `crop_mode="full"` (validation/evaluation): returns full-resolution aligned images
      without random cropping or augmentation.
    """

    def __init__(
        self,
        lr_dir: str | Path,
        hr_dir: str | Path,
        scale: int = 4,
        patch_size: int = 64,
        crop_mode: Literal["random", "full"] = "random",
        augment: bool = True,
        max_images: int | None = None,
    ) -> None:
        self.lr_files = list_image_files(lr_dir)
        self.hr_files = list_image_files(hr_dir)

        if len(self.lr_files) != len(self.hr_files):
            raise ValueError(
                f"LR/HR count mismatch: {len(self.lr_files)} in {lr_dir} vs "
                f"{len(self.hr_files)} in {hr_dir}"
            )

        if max_images is not None:
            self.lr_files = self.lr_files[:max_images]
            self.hr_files = self.hr_files[:max_images]

        self.scale = scale
        self.patch_size = patch_size
        self.crop_mode = crop_mode
        self.augment = augment and (crop_mode == "random")

    def __len__(self) -> int:
        return len(self.lr_files)

    def _crop_pair(
        self, lr_img: Image.Image, hr_img: Image.Image
    ) -> tuple[Image.Image, Image.Image]:
        lr_w, lr_h = lr_img.size
        ps = self.patch_size

        if lr_w < ps or lr_h < ps:
            lr_img = lr_img.resize((ps, ps), Image.Resampling.BICUBIC)
            hr_img = hr_img.resize((ps * self.scale, ps * self.scale), Image.Resampling.BICUBIC)
            x, y = 0, 0
        else:
            x = random.randint(0, lr_w - ps)
            y = random.randint(0, lr_h - ps)

        lr_patch = lr_img.crop((x, y, x + ps, y + ps))
        hr_patch = hr_img.crop(
            (x * self.scale, y * self.scale, (x + ps) * self.scale, (y + ps) * self.scale)
        )
        return lr_patch, hr_patch

    @staticmethod
    def _augment_pair(lr_img: Image.Image, hr_img: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() > 0.5:
            lr_img = TF.hflip(lr_img)
            hr_img = TF.hflip(hr_img)
        if random.random() > 0.5:
            lr_img = TF.vflip(lr_img)
            hr_img = TF.vflip(hr_img)
        if random.random() > 0.5:
            angle = random.choice((90, 180, 270))
            lr_img = TF.rotate(lr_img, angle)
            hr_img = TF.rotate(hr_img, angle)
        return lr_img, hr_img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        lr_path = self.lr_files[idx]
        hr_path = self.hr_files[idx]

        with Image.open(lr_path) as lr_raw, Image.open(hr_path) as hr_raw:
            lr_img = lr_raw.convert("RGB")
            hr_img = hr_raw.convert("RGB")

        if self.crop_mode == "random":
            lr_img, hr_img = self._crop_pair(lr_img, hr_img)
            if self.augment:
                lr_img, hr_img = self._augment_pair(lr_img, hr_img)

        return TF.to_tensor(lr_img), TF.to_tensor(hr_img), lr_path.name
