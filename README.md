# `night_restore_edge`

Edge-optimized 4× denoising and super-resolution for dark night-scene imagery, productionizing from a PyTorch `RRDBNet` (`RealESRGAN_x4plus`) workflow into a modular, ONNX-quantized, CI-tested repository.

---

## Dataset & Key EDA Findings

Paired low-light denoising & 4× super-resolution dataset (`dlp-26t2-nppe3`):

| Split | Image Pairs | Input (LR) Resolution | Target (HR) Resolution | Scale |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 1,105 | `256 × 160` RGB | `1024 × 640` RGB | 4× |
| **Validation** | 267 | `256 × 160` RGB | `1024 × 640` RGB | 4× |
| **Test** | 60 | `256 × 160` RGB | — | 4× |

**Key Observations Driving Engineering Decisions:**
- **Extreme low-light pixel distribution:** Pixel intensities cluster tightly in **`10–70`** (peaking around **`20–40`** out of `255`), confirming dark night-scene sensor imagery rather than standard daytime photographs.
- **Why domain fine-tuning is required:** Pretrained `RealESRGAN_x4plus` weights are trained on bright general photography; fine-tuning adapts the `RRDBNet` residual blocks to heavy low-light sensor noise (starting from a **33.02 dB** grayscale PSNR Bicubic reference).
- **Why night-calibrated Static INT8 quantization matters:** Calibrating ONNX INT8 activation ranges on real dark validation images prevents wasting quantization levels on bright pixel ranges (`100–255`) that rarely appear in night scenes, preserving shadow detail on edge CPUs.

---

## Quickstart

```bash
uv sync --extra dev --python 3.12
.venv/bin/ruff check .
.venv/bin/pytest
```
