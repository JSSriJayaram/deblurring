# HDC 2021 Text Deblurring: Complete Project Report

## 1. The problem
The Helsinki Deblur Challenge 2021 (HDC2021) photographs printed text with two cameras at the same time:
- **CAM01** is in focus and gives the **sharp ground truth (GT)**.
- **CAM02** is deliberately out of focus and gives the **blurred input**.

There are **20 blur levels** (0 = almost sharp, 19 = extreme). The text is random letters in **Times New Roman** and **Verdana**.
The goal is to recover the sharp image from the blurred one, so that **OCR can read the text again**.
The official rule says a level **passes when OCR reads at least 70 % of the characters correctly.**

Each level has 200 training pairs (we use 178 to train, 20 to validate and 2 as an internal test) and **40 official test pairs** (20 Times and 20 Verdana).
All reported numbers come from the 40 test pairs, which no model saw during training.

## 2. How blur works: the forward model
A defocused lens spreads every point of light into a disk, called the **point spread function (PSF)** or **kernel** *k*:

    blurred = Distort( k * sharp ) + noise          (* = convolution)

- **Kernel k (701×701):** estimated from the training pairs by least squares in the Fourier domain, where convolution becomes multiplication:
  K(f) = Σ conj(Xᵢ(f))·Yᵢ(f) / (Σ |Xᵢ(f)|² + λ).
- **Radial lens distortion:** r' = r·(1 + a·r² + b·r⁴), with a and b fitted by gradient descent.
- **PSF calibration images:** photos of the empty paper. They are subtracted from each photo to remove uneven brightness.

At level 17 the blur is a disk about **350 px wide**, so each pixel is an average over roughly 100,000 sharp pixels.

## 3. Why simple inversion fails
In the Fourier domain the blur gives Y = K·X + N. Dividing by K (inverse or Wiener filtering) blows up the noise wherever K ≈ 0, and a disk blur has many such frequencies.
That makes the problem **ill-posed**: many sharp images fit the same blurred photo.
We confirmed this by experiment: Wiener filtering gave **negative PSNR** at levels 15 and 17 (folder `03_other_experiments/03`).
Solving it needs **prior knowledge** of what text looks like, which is what a neural network learns.

## 4. Our method: U-Net (main pipeline, every level)
1. **Calibration:** subtract the PSF calibration image, measure the font size, letter width and line positions from real training lines, then fit the forward model (section 2).
2. **Synthetic pretraining:** render random text in both fonts, blur it with *our* forward model and add noise. This gives unlimited training pairs.
3. **Real fine-tuning:** train on the 178 real pairs and keep the epoch that is best on validation. Digit-rich synthetic pages are mixed in so the model does not forget digits.
4. **U-Net:** a 5-scale encoder–decoder with skip connections (16 base channels).
   - It takes the undistorted blurred image and predicts the sharp image.
   - Loss: L1 + 0.1·MSE.
   - Mixed precision (fp16) on Kaggle T4/P100 GPUs.
5. **Curriculum learning (levels 15–19):** each level starts from the previous level's U-Net instead of random weights, the way a student learns easier lessons first.
   This was the biggest single improvement for hard levels: level 17 went from **15.46 → 18.07 dB**, and level 16 OCR from **51 % → 79 %**.

## 5. Diffusion refinement (levels 12, 14, 15, 16)
This is a conditional **denoising diffusion model** placed on top of the frozen U-Net.
- It learns the *remaining error* (sharp − U-Net output), conditioned on the U-Net output and the blurred image.
- At test time it starts from noise and removes it step by step (DDIM sampling, 4–10 steps), working in overlapping 384 px tiles.
- How much of its correction to add (the "strength") and which sampler to use were chosen per font on validation, using OCR.
- On the test set it helped levels 12 and 14 (Tesseract character error rate 39 → 32 % and 46 → 39 %), and helped OCR at level 16 (49 → 38 % error).
- Diffusion models were trained only for these 4 levels.

## 6. OCR (our own models)
We trained two OCR models, a **CRNN** (a convolutional network plus a recurrent network) and a **Mamba** (state-space) model.
- Both use CTC loss and work on single text lines cut from the image.
- They were trained on synthetic text with realistic degradations ("robust" versions).
- Both read the sharp GT at **100 %**, so any drop in accuracy comes from the image, not the OCR.

**Metrics used:**
- **Character accuracy** = 1 − (edit distance ÷ number of true characters)
- **Word (token) accuracy** = share of true words read exactly
- **Letters correct** = true letters found in order in the reading, e.g. 28/30

## 7. Main results: all levels (official 40 test images per level)
| Level | Model | PSNR blurred | PSNR U-Net | SSIM U-Net | CRNN char | Mamba char | CRNN word | Mamba word | Pass ≥70% |
|---|---|---|---|---|---|---|---|---|---|
| 0 | U-Net v2/v3 | 20.81 | 27.04 | 0.912 | 100.0% | 100.0% | 100.0% | 100.0% | ✅ |
| 1 | U-Net v2/v3 | 22.53 | 27.05 | 0.936 | 100.0% | 100.0% | 100.0% | 100.0% | ✅ |
| 2 | U-Net v2/v3 | 19.18 | 27.07 | 0.937 | 100.0% | 100.0% | 100.0% | 100.0% | ✅ |
| 3 | U-Net v2/v3 | 17.37 | 25.29 | 0.933 | 100.0% | 100.0% | 100.0% | 100.0% | ✅ |
| 4 | U-Net v2/v3 | 16.29 | 24.88 | 0.930 | 99.9% | 99.9% | 99.4% | 99.4% | ✅ |
| 5 | U-Net v2/v3 | 15.73 | 24.21 | 0.925 | 99.8% | 99.8% | 98.7% | 98.4% | ✅ |
| 6 | U-Net v2/v3 | 15.41 | 23.47 | 0.924 | 99.9% | 99.7% | 99.2% | 96.7% | ✅ |
| 7 | U-Net v2/v3 | 15.18 | 22.93 | 0.915 | 99.8% | 99.8% | 98.5% | 98.0% | ✅ |
| 8 | U-Net v2/v3 | 14.50 | 22.06 | 0.917 | 99.2% | 98.9% | 93.3% | 90.2% | ✅ |
| 9 | U-Net v2/v3 | 14.38 | 21.36 | 0.912 | 97.7% | 97.7% | 83.1% | 83.0% | ✅ |
| 12 | U-Net v2/v3 | 14.12 | 21.30 | 0.910 | 94.5% | 94.1% | 66.7% | 59.0% | ✅ |
| 14 | U-Net v2/v3 | 13.97 | 20.90 | 0.907 | 92.0% | 92.0% | 55.7% | 53.5% | ✅ |
| 15 | U-Net curriculum | 13.90 | 18.04 | 0.880 | 60.2% | 62.8% | 7.6% | 10.0% | ❌ |
| 16 | U-Net curriculum | 13.07 | 19.50 | 0.895 | 79.0% | 77.1% | 22.8% | 19.8% | ✅ |
| 17 | U-Net curriculum | 12.93 | 18.07 | 0.883 | 53.6% | 50.5% | 1.9% | 5.2% | ❌ |
| 18 | U-Net curriculum | 12.62 | 16.95 | 0.877 | 30.8% | 25.7% | 1.6% | 2.2% | ❌ |
| 19 | U-Net curriculum | 12.48 | 15.96 | 0.864 | 13.5% | 7.6% | 0.0% | 0.0% | ❌ |

**Summary:**
- **We pass levels 0–14 and 16.** Levels 0–9 are essentially perfect: at least 97.6 % character accuracy, from blurred inputs that OCR reads at 0–60 %.
- **Level 15 (60 %) is the next fix.** Its blur is weaker than level 16's, so retraining it starting from the level 16 model should push it past 70 %.
- **Levels 17–19 do not pass.** Section 9 shows this is close to the physical limit.

Levels 10, 11 and 13 were trained separately and are not in this package.

## 8. Sample 43 (Times New Roman, training set) at every level (folder `01`)
Each `level_XX/` folder holds:
- `1_gt_sharp.png`
- `2_blurred_input.png`
- `3_unet_deblurred.png`
- `4_diffusion_deblurred.png` (levels 12, 14, 15, 16 only)
- `true_text.txt`
- `results.csv`

`overview_all_levels.png` shows every level in one picture.
Notes:
- Sample 43 is a **training** image, so its scores are higher than on the test set.
- The U-Net column uses the best U-Net for each level (curriculum for 15–19).
- The diffusion model sits on the v3 U-Net it was trained with.

| Level | Image | PSNR | SSIM | CRNN char | CRNN word | CRNN letters | Mamba char | Mamba word | Mamba letters |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Blurred | 20.23 | 0.420 | 100.0% | 100.0% | 28/28 | 100.0% | 100.0% | 28/28 |
| 0 | U-Net | 31.51 | 0.853 | 100.0% | 100.0% | 28/28 | 100.0% | 100.0% | 28/28 |
| 1 | Blurred | 21.73 | 0.449 | 100.0% | 100.0% | 29/29 | 100.0% | 100.0% | 29/29 |
| 1 | U-Net | 34.79 | 0.945 | 100.0% | 100.0% | 29/29 | 100.0% | 100.0% | 29/29 |
| 2 | Blurred | 19.30 | 0.422 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 2 | U-Net | 32.84 | 0.959 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 3 | Blurred | 17.58 | 0.411 | 96.9% | 66.7% | 29/30 | 87.5% | 33.3% | 27/30 |
| 3 | U-Net | 30.39 | 0.955 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 4 | Blurred | 16.69 | 0.404 | 59.4% | 25.0% | 16/29 | 46.9% | 25.0% | 12/29 |
| 4 | U-Net | 28.67 | 0.945 | 100.0% | 100.0% | 29/29 | 100.0% | 100.0% | 29/29 |
| 5 | Blurred | 15.43 | 0.411 | 15.6% | 0.0% | 5/30 | 12.5% | 0.0% | 2/30 |
| 5 | U-Net | 27.29 | 0.942 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 6 | Blurred | 16.12 | 0.410 | 12.5% | 0.0% | 2/28 | 9.4% | 0.0% | 1/28 |
| 6 | U-Net | 26.96 | 0.947 | 100.0% | 100.0% | 28/28 | 100.0% | 100.0% | 28/28 |
| 7 | Blurred | 15.02 | 0.412 | 12.5% | 0.0% | 2/30 | 12.5% | 0.0% | 2/30 |
| 7 | U-Net | 25.33 | 0.932 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 8 | Blurred | 14.91 | 0.456 | 3.1% | 0.0% | 0/29 | 9.4% | 0.0% | 1/29 |
| 8 | U-Net | 25.00 | 0.937 | 100.0% | 100.0% | 29/29 | 100.0% | 100.0% | 29/29 |
| 9 | Blurred | 14.54 | 0.452 | 9.4% | 0.0% | 2/30 | 6.2% | 0.0% | 0/30 |
| 9 | U-Net | 23.86 | 0.929 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 12 | Blurred | 14.12 | 0.456 | 0.0% | 0.0% | 0/30 | 3.1% | 0.0% | 1/30 |
| 12 | U-Net | 22.65 | 0.917 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 12 | Diffusion (ddim_10, strength 0.75) | 24.97 | 0.940 | 100.0% | 100.0% | 30/30 | 100.0% | 100.0% | 30/30 |
| 14 | Blurred | 13.69 | 0.449 | 0.0% | 0.0% | 0/30 | 0.0% | 0.0% | 0/30 |
| 14 | U-Net | 21.78 | 0.911 | 96.9% | 66.7% | 30/30 | 90.6% | 33.3% | 27/30 |
| 14 | Diffusion (one_step_x4, strength 0.5) | 23.32 | 0.926 | 93.8% | 66.7% | 28/30 | 90.6% | 33.3% | 27/30 |
| 15 | Blurred | 13.01 | 0.498 | 0.0% | 0.0% | 0/30 | 0.0% | 0.0% | 0/30 |
| 15 | U-Net | 22.52 | 0.886 | 96.9% | 66.7% | 29/30 | 90.6% | 0.0% | 27/30 |
| 15 | Diffusion (one_step_x4, strength 1.0) | 22.54 | 0.921 | 96.9% | 66.7% | 29/30 | 96.9% | 66.7% | 29/30 |
| 16 | Blurred | 12.99 | 0.516 | 0.0% | 0.0% | 0/30 | 0.0% | 0.0% | 0/30 |
| 16 | U-Net | 22.42 | 0.921 | 93.8% | 33.3% | 28/30 | 87.5% | 33.3% | 27/30 |
| 16 | Diffusion (ddim_4, strength 1.25) | 18.93 | 0.898 | 65.6% | 0.0% | 22/30 | 65.6% | 0.0% | 22/30 |
| 17 | Blurred | 13.28 | 0.527 | 0.0% | 0.0% | 0/28 | 0.0% | 0.0% | 0/28 |
| 17 | U-Net | 20.00 | 0.907 | 71.9% | 40.0% | 19/28 | 65.6% | 20.0% | 18/28 |
| 18 | Blurred | 13.08 | 0.553 | 0.0% | 0.0% | 0/29 | 0.0% | 0.0% | 0/29 |
| 18 | U-Net | 19.30 | 0.902 | 53.1% | 25.0% | 16/29 | 50.0% | 0.0% | 14/29 |
| 19 | Blurred | 13.09 | 0.555 | 0.0% | 0.0% | 0/29 | 0.0% | 0.0% | 0/29 |
| 19 | U-Net | 19.26 | 0.903 | 9.4% | 0.0% | 3/29 | 6.2% | 0.0% | 3/29 |

GT (sharp) reads 100 % at every level with both OCR models; those rows are in `sample43_results.csv`.

## 9. Research experiments (folder `03_other_experiments`)
| # | Experiment | Question | Result | Lesson |
|---|---|---|---|---|
| 01 | Curriculum learning | Does starting from the previous level's model help? | L16: 18.17 → 19.50 dB, OCR 51 → 79 %. L17: 15.46 → 18.07 dB | Yes, the biggest gain on hard levels |
| 02 | Diffusion refinement | Can a generative model sharpen U-Net outputs? | Helps at L12, L14, L16 (OCR); mixed at L15 | Useful, but costly to run |
| 03 | Wiener deconvolution + U-Net | Does classical inversion help? | Negative PSNR at L15/L17 | The blur is too ill-posed for linear inversion |
| 04 | Low-resolution (pooled) U-Net | Does a wider view per pixel help? | L17 test 15.98 dB, L15 15.74 dB | Worse than curriculum |
| 05 | OCR models | Train our own CRNN and Mamba | 100 % on sharp images | A reliable judge of image quality |
| 06 | Richer blur models (L17) | Is the blur model the weak point? | Lighting, refined kernel, 3×3 varying blur and CNN all stall at about 30 % unexplained | The blur model is already good |
| 07 | Noise check (L17) | What is the leftover error? | Unexplained 18.7 % vs measured sensor noise 19.6 % | The model is at the **noise floor** |
| 08 | Analysis-by-synthesis oracle | Does the blurred photo prefer the true text? (render text, blur it, compare) | True text beats the CRNN reading 91 %, a look-alike letter only 68 % | Works for whole lines, not single letters |
| 09 | Learned letter shapes + per-letter shift | Is font mismatch the problem? | Look-alike win rate 71 % (70 % with shifts) | Rendering was not the bottleneck |
| 10 | Photo-swap test | With *perfect* rendering (the real photo), can look-alike letters be told apart? | Only 60 % | At level 17, **look-alike letters are physically indistinguishable** under this noise |
| 11 | Visual comparisons | Side-by-side examples | – | – |

**Key insight:** above level 16 the photo no longer holds enough information to tell look-alike letters apart (B/8, i/t, U/V).
The best remaining approach there is **re-ranking whole-line OCR guesses** with the forward model, because the true text wins 87–94 % at line level.
Further gains need language priors, not better deblurring.

## 10. Folder guide
- `01_sample43_times_all_levels/`: sample-43 images, per-level results.csv, overview picture
- `02_results_csv/`: the all-levels summary, per-image evaluation for every level, and diffusion results
- `03_other_experiments/`: one folder per experiment, each with its own result files
- `04_model_settings_per_level/`: hyperparameters, training histories and metrics for each level's model (weights are kept on Kaggle and in `bundles/`)

## 11. Tools
PyTorch, Kaggle GPUs (T4/P100), Apple MPS for the final inference, Python (NumPy, SciPy, scikit-image, Pillow, pandas).

---

## 12. My best models on sample 43, and all models side by side (added 15 Nov 2026)

**`05_my_best_models_sample43/`**: my production U-Nets from `best_models_20261114.zip`, run on the same sample 43 (Times) image. Each was run with my own code (`level5_pipeline/04_forward_operator.py` and `09_unet_level5.py`): blurred minus the PSF background, then inverse radial distortion, then the U-Net, then the sharp PSF background added back. Level 11 uses the Times recipe from `selection.json`: 0.75 × v7_semantic epoch 30 plus 0.25 × v5_capture_glyphs.

| Level | Blurred PSNR | My U-Net PSNR | CRNN letters | Mamba letters |
|---|---|---|---|---|
| 5 | 15.47 | 24.16 | 30/30 | 30/30 |
| 9 | 14.58 | 23.07 | 30/30 | 30/30 |
| 10 | 14.15 | 23.75 | 29/29 | 29/29 |
| 11 | 14.16 | **25.07** | 29/29 | 29/29 |
| 13 | 14.42 | 22.62 | 29/30 | 29/30 |

**My diffusion models are not included.** The checkpoints contain weights only, and my diffusion inference code (network class, conditioning inputs and sampler) is not on this Mac. I rebuilt the network from the layer shapes and searched over possible designs. The best rebuild lowered pixel error by only 1.7% compared with my U-Net, while my logs show roughly 12% at levels 5 and 9. That is not a faithful reproduction, so no diffusion images are reported for levels 5, 9, 10, 11 and 13. Adding my diffusion script (from `G:\jayaram`) to this Mac would make those runs possible.

**`06_all_models_comparison_sample43/`**
- `comparison_grid_all_levels.png`: one row per level 0 to 19, with columns GT | Blurred | Our U-Net | Our diffusion | My U-Net. Each panel is a crop of the text region, labelled with PSNR and CRNN letters correct.
- `comparison_chart.png`: PSNR and CRNN character accuracy against blur level for every model.
- `all_models_sample43_full.csv`: every metric for every model (PSNR, SSIM, CRNN and Mamba character and token accuracy, letters correct, OCR text).
- `comparison_table_psnr_ocr.csv`: one row per level, one column per model.
- `best_model_per_level.csv`: the winner per level (most letters correct, then highest PSNR).

Findings:
- With my models filling in levels 10, 11 and 13, every level from 0 to 16 now reads at 93% or better on sample 43.
- At levels 5 and 9 both U-Nets read 30/30. Ours has higher PSNR (27.3 vs 24.2 and 23.9 vs 23.1), mostly from better background brightness, not sharper letters.
- Sample 43 is a training image, so these numbers are optimistic. The official per-level scores are in section 6 (40 test images per level).

**My diffusion results, from my own logs** (`selection.json` validation means and my 40-image test reports; not rerun on this Mac):

| Level | U-Net PSNR → +diffusion | U-Net OCR error → +diffusion |
|---|---|---|
| 5 | 23.84 → 24.37 dB | 18.1% → 9.9% (validation) |
| 9 | 22.54 → 23.31 dB | 22.9% → 19.4% (validation) |
| 10 | 21.85 → 22.24 dB | 18.27% → 16.79% (40-image test) |
| 11 | 21.51 → 21.79 dB | 21.29% → 19.97% (40-image test) |
| 13 | 22.47 → 23.17 dB | 20.6% → 17.5% (validation) |
