"""Unit tests for PairedNightDataset (zero real data required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.dataset import PairedNightDataset, list_image_files


def _create_dummy_pair_dirs(
    root: Path, count: int = 3, lr_size: tuple[int, int] = (32, 24), scale: int = 4
) -> tuple[Path, Path]:
    lr_dir = root / "lr"
    hr_dir = root / "hr"
    lr_dir.mkdir(parents=True)
    hr_dir.mkdir(parents=True)

    rng = np.random.default_rng(0)
    for i in range(count):
        lr_arr = rng.integers(10, 60, size=(lr_size[1], lr_size[0], 3), dtype=np.uint8)
        hr_arr = rng.integers(
            10, 60, size=(lr_size[1] * scale, lr_size[0] * scale, 3), dtype=np.uint8
        )
        Image.fromarray(lr_arr).save(lr_dir / f"img_{i:03d}.png")
        Image.fromarray(hr_arr).save(hr_dir / f"img_{i:03d}.png")

    # Add dotfiles/non-images to ensure dataset cleanly ignores them (e.g., macOS .DS_Store)
    (lr_dir / ".DS_Store").write_text("noise", encoding="utf-8")
    (hr_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    return lr_dir, hr_dir


def test_list_image_files_ignores_dotfiles_and_non_images(tmp_path: Path) -> None:
    lr_dir, _ = _create_dummy_pair_dirs(tmp_path, count=2)
    files = list_image_files(lr_dir)
    assert [f.name for f in files] == ["img_000.png", "img_001.png"]


def test_dataset_random_crop_mode(tmp_path: Path) -> None:
    lr_dir, hr_dir = _create_dummy_pair_dirs(tmp_path, count=2, lr_size=(40, 32), scale=4)
    ds = PairedNightDataset(
        lr_dir, hr_dir, scale=4, patch_size=16, crop_mode="random", augment=True
    )
    assert len(ds) == 2

    lr_t, hr_t, name = ds[0]
    assert lr_t.shape == (3, 16, 16)
    assert hr_t.shape == (3, 64, 64)
    assert name == "img_000.png"
    assert 0.0 <= float(lr_t.min()) <= float(lr_t.max()) <= 1.0


def test_dataset_full_mode_preserves_resolution(tmp_path: Path) -> None:
    lr_dir, hr_dir = _create_dummy_pair_dirs(tmp_path, count=2, lr_size=(32, 20), scale=4)
    ds = PairedNightDataset(lr_dir, hr_dir, scale=4, crop_mode="full", augment=False)
    lr_t, hr_t, _ = ds[1]
    assert lr_t.shape == (3, 20, 32)
    assert hr_t.shape == (3, 80, 128)


def test_dataset_mismatch_raises(tmp_path: Path) -> None:
    lr_dir, hr_dir = _create_dummy_pair_dirs(tmp_path, count=2)
    (hr_dir / "img_001.png").unlink()
    with pytest.raises(ValueError, match="mismatch"):
        PairedNightDataset(lr_dir, hr_dir)
