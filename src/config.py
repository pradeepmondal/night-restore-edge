"""Typed YAML configuration loader for training, evaluation, and edge export."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PRETRAINED_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
)


@dataclass
class DataConfig:
    """Dataset paths and preprocessing hyperparameters."""

    train_lr_dir: str = "data/train/train"
    train_hr_dir: str = "data/train/gt"
    val_lr_dir: str = "data/val/val"
    val_hr_dir: str = "data/val/gt"
    test_dir: str = "data/test"
    patch_size: int = 64
    scale: int = 4
    num_workers: int = 2


@dataclass
class ModelConfig:
    """RRDBNet architecture and pretrained weight settings."""

    num_in_ch: int = 3
    num_out_ch: int = 3
    scale: int = 4
    num_feat: int = 64
    num_block: int = 23
    num_grow_ch: int = 32
    pretrained_url: str = DEFAULT_PRETRAINED_URL
    pretrained_path: str = "weights/RealESRGAN_x4plus.pth"


@dataclass
class LossConfig:
    """Loss function weights for controlled ablations (e.g., L1 vs. L1 + SSIM)."""

    l1_weight: float = 1.0
    ssim_weight: float = 0.0


@dataclass
class TrainConfig:
    """Optimization, scheduling, precision, and checkpointing hyperparameters."""

    epochs: int = 70
    batch_size: int = 4
    lr: float = 1e-4
    eta_min: float = 1e-6
    grad_clip_norm: float = 1.0
    amp: bool = True
    seed: int = 42
    output_dir: str = "outputs/baseline_l1"
    val_every_epochs: int = 1


@dataclass
class WandbConfig:
    """Optional Weights & Biases tracking settings (disabled by default for offline/CI safety)."""

    enabled: bool = False
    project: str = "night-restore-edge"
    entity: str | None = None
    run_name: str | None = None
    log_images_every: int = 10


@dataclass
class HubConfig:
    """Optional Hugging Face Hub publishing settings."""

    enabled: bool = False
    repo_id: str | None = None


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration combining all sub-configs."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    hub: HubConfig = field(default_factory=HubConfig)


def _merge_dataclass(cls: type[Any], values: dict[str, Any] | None) -> Any:
    """Instantiate a dataclass from a dict, rejecting unknown keys to catch YAML typos early."""
    if not values:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(values.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config key(s) for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    valid_sections = set(ExperimentConfig.__dataclass_fields__.keys())
    unknown_sections = set(raw.keys()) - valid_sections
    if unknown_sections:
        raise ValueError(f"Unknown top-level config section(s): {sorted(unknown_sections)}")

    cfg = ExperimentConfig(
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        loss=_merge_dataclass(LossConfig, raw.get("loss")),
        train=_merge_dataclass(TrainConfig, raw.get("train")),
        wandb=_merge_dataclass(WandbConfig, raw.get("wandb")),
        hub=_merge_dataclass(HubConfig, raw.get("hub")),
    )

    if cfg.data.scale != cfg.model.scale:
        raise ValueError(
            f"Scale mismatch: data.scale={cfg.data.scale} != model.scale={cfg.model.scale}"
        )
    if cfg.loss.l1_weight < 0 or cfg.loss.ssim_weight < 0:
        raise ValueError("Loss weights must be non-negative.")
    if cfg.loss.l1_weight == 0 and cfg.loss.ssim_weight == 0:
        raise ValueError("At least one loss weight (l1_weight or ssim_weight) must be > 0.")

    return cfg


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Serialize an ExperimentConfig back to YAML for reproducible experiment snapshots."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)
