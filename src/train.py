"""Training pipeline for RRDBNet night-scene 4x denoising and super-resolution.

Supports:
- Typed YAML configuration (`configs/baseline_l1.yaml`, `configs/ablation_l1_ssim.yaml`)
- Automatic Mixed Precision (AMP) on CUDA with safe unscaled gradient clipping
- Full-resolution validation tracking RGB PSNR, Grayscale PSNR (Kaggle-comparable), and SSIM
- Optional Weights & Biases experiment tracking (`wandb.enabled` / `--wandb`)
- Optional Hugging Face Hub checkpoint upload (`hub.enabled` / `--push-to-hub`)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import ExperimentConfig, load_config, save_config
from src.dataset import PairedNightDataset
from src.metrics import RestorationLoss, compute_psnr, compute_ssim, tensor_to_uint8_rgb
from src.model import (
    build_model,
    count_parameters,
    download_pretrained_weights,
    load_checkpoint,
)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    """Resolve compute device (`cuda` -> `mps` -> `cpu` when `requested == 'auto'`)."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def apply_data_dir_override(cfg: ExperimentConfig, data_dir: str | Path) -> ExperimentConfig:
    """Point all dataset splits to a single root directory (handy on Colab / Drive)."""
    root = Path(data_dir)
    cfg.data.train_lr_dir = str(root / "train" / "train")
    cfg.data.train_hr_dir = str(root / "train" / "gt")
    cfg.data.val_lr_dir = str(root / "val" / "val")
    cfg.data.val_hr_dir = str(root / "val" / "gt")
    cfg.data.test_dir = str(root / "test")
    return cfg


@torch.no_grad()
def validate_epoch(
    model: torch.nn.Module,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]],
    device: torch.device,
    *,
    num_preview_images: int = 0,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate model on full-resolution validation pairs.

    Returns mean `(psnr_rgb, psnr_gray, ssim)` and optional side-by-side preview images
    (Bicubic | Restored | Ground Truth) for W&B visual logging.
    """
    model.eval()
    psnr_rgb_list: list[float] = []
    psnr_gray_list: list[float] = []
    ssim_list: list[float] = []
    previews: list[dict[str, Any]] = []

    for idx, (lr_batch, hr_batch, names) in enumerate(val_loader):
        lr_batch = lr_batch.to(device)
        pred = model(lr_batch).clamp(0.0, 1.0)

        pred_u8 = tensor_to_uint8_rgb(pred)
        hr_u8 = tensor_to_uint8_rgb(hr_batch)

        psnr_rgb_list.append(compute_psnr(pred_u8, hr_u8, grayscale=False))
        psnr_gray_list.append(compute_psnr(pred_u8, hr_u8, grayscale=True))
        ssim_list.append(compute_ssim(pred_u8, hr_u8))

        if idx < num_preview_images:
            lr_u8 = tensor_to_uint8_rgb(lr_batch)
            bicubic_img = Image.fromarray(lr_u8).resize(
                (hr_u8.shape[1], hr_u8.shape[0]), Image.Resampling.BICUBIC
            )
            panel = np.concatenate([np.array(bicubic_img), pred_u8, hr_u8], axis=1)
            previews.append({"name": names[0], "panel": panel})

    metrics = {
        "psnr_rgb": float(np.mean(psnr_rgb_list)),
        "psnr_gray": float(np.mean(psnr_gray_list)),
        "ssim": float(np.mean(ssim_list)),
    }
    return metrics, previews


def upload_artifacts_to_hub(output_dir: Path, repo_id: str) -> None:
    """Upload trained checkpoint and experiment metadata to Hugging Face Hub."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    run_prefix = output_dir.name
    for filename in ("best_model.pth", "config_snapshot.yaml", "training_history.json"):
        local_path = output_dir / filename
        if local_path.is_file():
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=f"{run_prefix}/{filename}",
                repo_id=repo_id,
                repo_type="model",
            )


def train(
    cfg: ExperimentConfig,
    *,
    device_name: str = "auto",
    from_scratch: bool = False,
    max_val_images: int | None = None,
) -> dict[str, Any]:
    """Run the full training and validation loop and persist artifacts to `cfg.train.output_dir`."""
    seed_everything(cfg.train.seed)
    device = select_device(device_name)
    use_amp = bool(cfg.train.amp and device.type == "cuda")

    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config_snapshot.yaml")

    train_dataset = PairedNightDataset(
        lr_dir=cfg.data.train_lr_dir,
        hr_dir=cfg.data.train_hr_dir,
        scale=cfg.data.scale,
        patch_size=cfg.data.patch_size,
        crop_mode="random",
        augment=True,
    )
    val_dataset = PairedNightDataset(
        lr_dir=cfg.data.val_lr_dir,
        hr_dir=cfg.data.val_hr_dir,
        scale=cfg.data.scale,
        crop_mode="full",
        augment=False,
        max_images=max_val_images,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(cfg.model).to(device)
    if not from_scratch:
        weights_file = download_pretrained_weights(
            cfg.model.pretrained_url, cfg.model.pretrained_path
        )
        load_checkpoint(model, weights_file, device=device, strict=True)

    criterion = RestorationLoss(
        l1_weight=cfg.loss.l1_weight,
        ssim_weight=cfg.loss.ssim_weight,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.train.epochs), eta_min=cfg.train.eta_min
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wandb_run: Any = None
    if cfg.wandb.enabled:
        import wandb

        wandb_run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.run_name,
            config=asdict(cfg),
        )

    print(
        f"Training RRDBNet ({count_parameters(model):,} params) on {device} "
        f"[AMP={use_amp}, L1={cfg.loss.l1_weight}, SSIM={cfg.loss.ssim_weight}]"
    )

    history: list[dict[str, float | int]] = []
    best_psnr_gray = -float("inf")
    best_psnr_rgb = -float("inf")
    best_ssim = -float("inf")
    best_epoch = 0
    best_ckpt_path = output_dir / "best_model.pth"

    try:
        for epoch in range(1, cfg.train.epochs + 1):
            model.train()
            epoch_loss = 0.0
            num_batches = 0
            current_lr = optimizer.param_groups[0]["lr"]

            progress = tqdm(
                train_loader, desc=f"Epoch [{epoch:02d}/{cfg.train.epochs}]", leave=False
            )
            for lr_batch, hr_batch, _ in progress:
                lr_batch = lr_batch.to(device, non_blocking=pin_memory)
                hr_batch = hr_batch.to(device, non_blocking=pin_memory)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(lr_batch)
                    loss = criterion(pred, hr_batch)

                scaler.scale(loss).backward()
                # Always unscale gradients before clipping when using AMP GradScaler
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=cfg.train.grad_clip_norm
                )
                scaler.step(optimizer)
                scaler.update()

                batch_loss = float(loss.item())
                epoch_loss += batch_loss
                num_batches += 1
                progress.set_postfix(loss=f"{batch_loss:.5f}", lr=f"{current_lr:.2e}")

            avg_train_loss = epoch_loss / max(1, num_batches)
            scheduler.step()

            record: dict[str, float | int] = {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "lr": current_lr,
            }

            should_validate = epoch % cfg.train.val_every_epochs == 0 or epoch == cfg.train.epochs
            if should_validate:
                log_previews = (
                    2
                    if (
                        wandb_run is not None
                        and cfg.wandb.log_images_every > 0
                        and (epoch % cfg.wandb.log_images_every == 0 or epoch == cfg.train.epochs)
                    )
                    else 0
                )
                val_metrics, previews = validate_epoch(
                    model, val_loader, device, num_preview_images=log_previews
                )
                record.update(
                    {
                        "val_psnr_rgb": val_metrics["psnr_rgb"],
                        "val_psnr_gray": val_metrics["psnr_gray"],
                        "val_ssim": val_metrics["ssim"],
                    }
                )

                if val_metrics["psnr_gray"] > best_psnr_gray:
                    best_psnr_gray = val_metrics["psnr_gray"]
                    best_psnr_rgb = val_metrics["psnr_rgb"]
                    best_ssim = val_metrics["ssim"]
                    best_epoch = epoch
                    torch.save(model.state_dict(), best_ckpt_path)

                print(
                    f"Epoch [{epoch:02d}/{cfg.train.epochs}] "
                    f"Loss: {avg_train_loss:.5f} | "
                    f"Val PSNR (RGB/Gray): "
                    f"{val_metrics['psnr_rgb']:.2f}/{val_metrics['psnr_gray']:.2f} dB | "
                    f"SSIM: {val_metrics['ssim']:.4f} | "
                    f"Best Gray: {best_psnr_gray:.2f} dB (ep {best_epoch}) | "
                    f"LR: {current_lr:.2e}"
                )

                if wandb_run is not None:
                    import wandb

                    log_payload: dict[str, Any] = {
                        "train/loss": avg_train_loss,
                        "train/lr": current_lr,
                        "val/psnr_rgb": val_metrics["psnr_rgb"],
                        "val/psnr_gray": val_metrics["psnr_gray"],
                        "val/ssim": val_metrics["ssim"],
                        "val/best_psnr_gray": best_psnr_gray,
                    }
                    if previews:
                        log_payload["val/samples"] = [
                            wandb.Image(
                                p["panel"],
                                caption=f"{p['name']} (Bicubic | Restored | GT)",
                            )
                            for p in previews
                        ]
                    wandb_run.log(log_payload, step=epoch)
            elif wandb_run is not None:
                wandb_run.log({"train/loss": avg_train_loss, "train/lr": current_lr}, step=epoch)

            history.append(record)
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    summary: dict[str, Any] = {
        "best_epoch": best_epoch,
        "best_psnr_gray": best_psnr_gray,
        "best_psnr_rgb": best_psnr_rgb,
        "best_ssim": best_ssim,
        "checkpoint_path": str(best_ckpt_path),
        "history": history,
    }
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if cfg.hub.enabled and cfg.hub.repo_id:
        print(f"Uploading artifacts to Hugging Face Hub: {cfg.hub.repo_id}")
        upload_artifacts_to_hub(output_dir, cfg.hub.repo_id)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune RRDBNet on paired night scenes.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional root dataset directory containing train/, val/, test/.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu.")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--run-name", type=str, default=None, help="Override W&B run name.")
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        help="Hugging Face Hub repo_id (e.g. username/night-restore-edge).",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Skip downloading/loading RealESRGAN_x4plus pretrained weights.",
    )
    parser.add_argument(
        "--max-val-images",
        type=int,
        default=None,
        help="Optional cap on validation images per epoch for quick debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.data_dir:
        apply_data_dir_override(cfg, args.data_dir)
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.wandb:
        cfg.wandb.enabled = True
    if args.run_name:
        cfg.wandb.run_name = args.run_name
    if args.push_to_hub:
        cfg.hub.enabled = True
        cfg.hub.repo_id = args.push_to_hub

    train(
        cfg,
        device_name=args.device,
        from_scratch=args.from_scratch,
        max_val_images=args.max_val_images,
    )


if __name__ == "__main__":
    main()
