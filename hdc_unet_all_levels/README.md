# HDC2021 U-Net deblurring — all levels (no diffusion)

Trained on Kaggle (one private notebook per level: `srijayaram/hdc2021-levelN-unet-deblurring`).
Only small bundles are kept here (~8 MB per level, no images).

## Contents
- `train_level.py` — training script template (`__L__` = level). Steps: PSF background subtraction →
  text-geometry calibration from real training lines → blur kernel (best disk radius, then joint kernel +
  lens-distortion fit) → synthetic pretraining (4,000 samples) → real fine-tuning (40 epochs, best on
  validation) → evaluation on the official 40-pair test set.
- `restore.py` — rebuilds the models from a bundle and reproduces outputs without retraining.
- `bundles/level_XX/` — `forward.pt` (kernel + distortion), `unet.pt` (weights), `hyperparameters.json`,
  `geometry_calibration.json`, `split.json`, training histories, `results.json` and per-image test/validation metrics.

## Reproduce without retraining
Whole official test set for a level (needs that level's `CAM01_focused/` and `CAM02_blurred/` test folders):

```
python3 restore.py --bundle bundles/level_07 --test-root /path/to/steps_5_to_9 --out-dir reproduced/level_07
```

Single image:

```
python3 restore.py --bundle bundles/level_07 --blurred blurred.tif --psf-sharp CAM01_PSF.tif --psf-blurred CAM02_PSF.tif --out deblurred.png
```

Verified for level 7: re-running from the bundle gave 22.926 dB mean PSNR on all 40 test pairs,
within 0.004 dB of the saved per-image scores (training used fp16; restore runs fp32).
