# Physics-Informed U-Net for Deblurring Defocused Text (HDC 2021)

Restoring heavily out-of-focus photographs of printed text so that OCR can read them again, on the **Helsinki Deblur Challenge 2021 (HDC2021)** dataset.
The core idea: **measure the camera's physics first** (blur kernel, lens distortion, background lighting, noise), then use that physics to clean the input and generate unlimited training data for a compact U-Net.

**Highlights**
- Levels **0–14 and 16 pass** the official HDC criterion (≥ 70 % OCR character accuracy) on the 40 held-out test images per level.
- Levels 0–9: **≥ 97.7 % OCR character accuracy**, from blurred inputs OCR reads at 0–60 %.
- PSNR gains of **+6 to +9 dB** over the blurred input (e.g. level 5: 15.73 → 24.21 dB, SSIM 0.925).
- **Curriculum learning** raised level 16 OCR from **51 % to 79 %** and level 17 from 15.46 to 18.07 dB.
- Showed experimentally that levels 17–19 are limited by the **sensor-noise floor**, not by the model.

---

## 1. Problem

HDC2021 photographs the same printed text with two cameras through a beam splitter:
- **CAM01**, in focus, gives the sharp ground truth.
- **CAM02**, deliberately defocused, gives the blurred input.

| Item | Details |
|---|---|
| Blur levels | **20** (0 = almost sharp, 19 = extreme) |
| Fonts | Times New Roman and Verdana, random characters |
| Image size | 1460 × 2360, 16-bit |
| Data per level | 200 training pairs (178 train / 20 validation / 2 internal test) + **40 official test pairs** |
| Pass rule | OCR reads **≥ 70 %** of the characters correctly |

Why it is hard:
- Defocus spreads each point into a disk. At level 17 the disk is **~350 px wide**, so each output pixel averages ~100,000 sharp pixels.
- Deblurring is **ill-posed**: the blur destroys many frequencies, so many sharp images explain the same photo.
- The real camera adds lens distortion, uneven lighting and sensor noise.
- About 200 real pairs per level is far too few to train a deep network from scratch.

## 2. Forward model: measuring the camera

```
blurred = D( k * sharp ) + background + noise          (* = 2-D convolution)
```

| Component | What it is | How I estimated it |
|---|---|---|
| Kernel `k` | 701 × 701 defocus PSF | Least squares in the Fourier domain: `K(f) = Σ conj(Xᵢ)·Yᵢ / (Σ|Xᵢ|² + λ)` |
| Distortion `D` | radial lens model `r' = r·(1 + a·r² + b·r⁴)` | `a`, `b` fitted by gradient descent through a differentiable grid-sample |
| Background | uneven paper and lighting | taken from the HDC PSF calibration photos (`psf_blurred`, `psf_sharp`) |
| Noise | multiplicative Gaussian | `y·(1 + η)`, η ~ N(0, 0.001) |

The fitted kernel is a flat-topped disc (the classic defocus PSF) whose width grows with the level.

## 3. Pipeline

```
blurred photo
   │ 1. subtract psf_blurred          → removes uneven lighting, leaves only the ink
   │ 2. undistort with learned D      → the U-Net only has to undo blur + noise
   ▼
 U-Net  (1 × 1460 × 2360 in → 1 × 1460 × 2360 out)
   │ 3. add psf_sharp background back
   ▼
restored image ──► OCR (CRNN / Mamba) for evaluation
```

### 3.1 Synthetic training data
Only ~178 real pairs exist per level, so I generated matched pairs from the forward model:
1. Render random text (3 lines × 10 random letters and digits, both fonts) on a 600 × 400 canvas.
2. Resize to 2360 × 1460 and map to the ink range [−0.75, 0].
3. Convolve with the learned 701 × 701 kernel (FFT).
4. Apply the learned radial distortion.
5. Add multiplicative Gaussian noise.

This gives **4,000 synthetic pairs per level** for pre-training. They match the real camera because they come from the camera's own measured physics.

### 3.2 U-Net architecture
- Encoder–decoder with skip connections. Path: intro AvgPool → 4 encoders → bridge → 4 decoders → transposed-conv restore → 1 × 1 output → bilinear resize.
- ConvBlock = (3 × 3 conv → GroupNorm → LeakyReLU 0.1) × 2. GroupNorm is used because the batch is tiny on full-resolution images.
- Downsampling: 2 × 2 max-pool. Upsampling: learned 2 × 2 transposed convolution, then skip concatenation.
- Compact: **~1.9 M parameters** at 16 base channels for the all-levels models (table 4.1), and **~487 K** at 8 base channels for the separate level 5, 9, 10, 11 and 13 models. The bottleneck is 128 × 45 × 73, so each bottleneck pixel sees a region larger than the blur disc.

### 3.3 Training
1. **Pre-train** on synthetic pairs.
2. **Fine-tune** on the 178 real pairs, mixing in digit-rich synthetic pages so the model doesn't forget digits. Keep the epoch that scores best on validation.
3. Loss: **L1 + 0.1·MSE**. Mixed precision (fp16) on Kaggle T4/P100 GPUs.
4. **Curriculum (levels 15–19):** initialise each level from the previous level's trained U-Net instead of random weights.

### 3.4 Diffusion refinement (optional stage)
A conditional residual diffusion model sits on top of the frozen U-Net:
- It learns the remaining error `(sharp − U-Net)/0.25`, conditioned on the blurred input and the U-Net output.
- Design: x₀-prediction, cosine schedule with 1,000 steps, DDIM sampling (one step, averaged over 4 seeds), overlapping 384 px tiles.
- The correction strength and the sampler are chosen per font on validation OCR.

## 4. Results

### 4.1 All levels: official 40 test images per level

| Level | Model | PSNR blurred | PSNR U-Net | SSIM | CRNN char acc | Mamba char acc | Pass |
|---|---|---|---|---|---|---|---|
| 0 | U-Net | 20.81 | 27.04 | 0.912 | 100.0 % | 100.0 % | ✅ |
| 1 | U-Net | 22.53 | 27.05 | 0.936 | 100.0 % | 100.0 % | ✅ |
| 2 | U-Net | 19.18 | 27.07 | 0.937 | 100.0 % | 100.0 % | ✅ |
| 3 | U-Net | 17.37 | 25.29 | 0.933 | 100.0 % | 100.0 % | ✅ |
| 4 | U-Net | 16.29 | 24.88 | 0.930 | 99.9 % | 99.9 % | ✅ |
| 5 | U-Net | 15.73 | 24.21 | 0.925 | 99.8 % | 99.8 % | ✅ |
| 6 | U-Net | 15.41 | 23.47 | 0.924 | 99.9 % | 99.7 % | ✅ |
| 7 | U-Net | 15.18 | 22.93 | 0.915 | 99.8 % | 99.8 % | ✅ |
| 8 | U-Net | 14.50 | 22.06 | 0.917 | 99.2 % | 98.9 % | ✅ |
| 9 | U-Net | 14.38 | 21.36 | 0.912 | 97.7 % | 97.7 % | ✅ |
| 12 | U-Net | 14.12 | 21.30 | 0.910 | 94.5 % | 94.1 % | ✅ |
| 14 | U-Net | 13.97 | 20.90 | 0.907 | 92.0 % | 92.0 % | ✅ |
| 15 | U-Net + curriculum | 13.90 | 18.04 | 0.880 | 60.2 % | 62.8 % | ❌ |
| 16 | U-Net + curriculum | 13.07 | 19.50 | 0.895 | **79.0 %** | 77.1 % | ✅ |
| 17 | U-Net + curriculum | 12.93 | 18.07 | 0.883 | 53.6 % | 50.5 % | ❌ |
| 18 | U-Net + curriculum | 12.62 | 16.95 | 0.877 | 30.8 % | 25.7 % | ❌ |
| 19 | U-Net + curriculum | 12.48 | 15.96 | 0.864 | 13.5 % | 7.6 % | ❌ |

Levels 10, 11 and 13 were trained separately (section 4.2). The OCR models read the sharp ground truth at 100 %, so any drop comes from the image, not from the OCR.

### 4.2 Levels 10, 11 and 13 and the diffusion stage

U-Net results on a single example (sample 43, Times):

| Level | Blurred PSNR | U-Net PSNR | OCR letters correct |
|---|---|---|---|
| 5 | 15.47 | 24.16 | 30/30 |
| 9 | 14.58 | 23.07 | 30/30 |
| 10 | 14.15 | 23.75 | 29/29 |
| 11 | 14.16 | 25.07 | 29/29 |
| 13 | 14.42 | 22.62 | 29/30 |

Diffusion refinement on top of the U-Net:

| Level | PSNR: U-Net → + diffusion | OCR error: U-Net → + diffusion |
|---|---|---|
| 5 | 23.84 → 24.37 dB | 18.1 % → 9.9 % (validation) |
| 9 | 22.54 → 23.31 dB | 22.9 % → 19.4 % (validation) |
| 10 | 21.85 → 22.24 dB | 18.27 % → 16.79 % (40-image test) |
| 11 | 21.51 → 21.79 dB | 21.29 % → 19.97 % (40-image test) |
| 13 | 22.47 → 23.17 dB | 20.6 % → 17.5 % (validation) |
| 12 | 22.65 → 25.34 dB (sample 43) | Tesseract CER 39 % → 32 % (test) |
| 14 | – | Tesseract CER 46 % → 39 % (test) |

## 5. Experiments

| # | Experiment | Question | Result | Lesson |
|---|---|---|---|---|
| 1 | **Physics preprocessing** (background subtraction + undistortion) | Should the U-Net learn lighting and distortion itself? | Removing them first leaves the network only blur + noise to undo | Physics outside the network makes a small model enough |
| 2 | **Synthetic pre-training** | Can 178 real pairs train a deblurring net? | Synthetic pre-training from the measured forward model, then real fine-tuning, passes levels 0–14 | Unlimited, camera-matched data beats a bigger model |
| 3 | **Curriculum learning** | Does starting from the previous level's model help? | L16: 18.17 → 19.50 dB, OCR **51 % → 79 %**; L17: 15.46 → 18.07 dB | The biggest single gain on hard levels |
| 4 | **Wiener deconvolution + U-Net** | Does classical inversion help as a first step? | Negative PSNR at levels 15 and 17 | The blur is too ill-posed for linear inversion; noise explodes where K ≈ 0 |
| 5 | **Low-resolution (pooled) U-Net** | Does a wider view per pixel help? | L17 15.98 dB, L15 15.74 dB | Worse than curriculum |
| 6 | **Diffusion refinement** | Can a generative stage sharpen letter edges? | +0.3 to +0.8 dB and lower OCR error at levels 5–14 | Useful at mid levels; one conditioned step is enough |
| 7 | **Richer blur models (L17)** | Is the forward model the weak point? | Lighting terms, refined kernel, 3 × 3 spatially varying blur and a CNN blur all stall at ~30 % unexplained signal | The blur model is already good |
| 8 | **Noise check (L17)** | What is the leftover error? | Unexplained 18.7 % vs measured sensor noise 19.6 % | The model sits at the **noise floor** |
| 9 | **Analysis-by-synthesis oracle** | Does the blurred photo prefer the true text? | True line beats the OCR reading 91 % of the time; a look-alike single letter only 68 % | Information survives at line level, not letter level |
| 10 | **Learned glyphs + per-letter shift** | Is font rendering the problem? | Look-alike win rate 71 % (70 % with shifts) | Rendering is not the bottleneck |
| 11 | **Photo-swap test** | With perfect rendering, can look-alike letters be told apart? | Only 60 % | At level 17, B/8, i/t and U/V are **physically indistinguishable** under this noise |
| 12 | **Out-of-distribution test** (CCTV number plate) | Does the model generalise to another camera? | Fails | The model is tied to the camera it was calibrated on, by design |

**Key insight:** above level 16 the photo no longer holds enough information to separate look-alike letters. Better deblurring cannot fix this. The next gains need **language priors and whole-line re-ranking** with the forward model, since the true line wins 87–94 % of the time at line level.

## 6. Evaluation metrics
- **PSNR** (dB), against the sharp ground truth.
- **SSIM**: structure, contrast and luminance similarity.
- **OCR character accuracy** = 1 − (Levenshtein edit distance ÷ number of true characters).
- **Word (token) accuracy**: the share of words read exactly.
- **Letters correct**: true letters found in order, e.g. 30/30.
- OCR judges: a CRNN (CNN → BiLSTM → CTC) and a Mamba state-space recogniser, both 100 % on the sharp images.

## 7. Interpretability
- Captured all **16 intermediate U-Net tensors** with PyTorch forward hooks, from the intro pool through encoders 1–4, the bridge (128 × 45 × 73), decoders 4–1 and restore to the output. Visualised the mean activation and the top channels at each stage.
- Visualised the preprocessing chain (raw → minus PSF → undistorted network input), the learned kernel profile, and each step of the synthetic pair generation.
- Visualised the diffusion forward noising and the reverse DDIM denoising of the residual.

## 8. Tech stack
Python · PyTorch (custom FFT convolution, differentiable grid-sample distortion, forward hooks, AMP) · NumPy · SciPy · scikit-image · Pillow · pandas · Matplotlib · Kaggle T4/P100 GPUs · Apple MPS for inference

## 9. Blind deblurring (level not given)

Everything above needs to know the blur level. This part estimates it from the photo itself (`blind/`).

- A defocus kernel is a disk, and its Fourier transform has rings where the signal drops to zero. The ring spacing gives the blur radius.
- I match the photo's power spectrum against a sharp-text spectrum for many radii and take the best one, then use the model of the nearest level.
- Zoomed photos: the scale is estimated from the line spacing, the photo is resized, then deblurred.

| Setting (levels 0–15, 640 test photos) | OCR accuracy | PSNR |
|---|---|---|
| True level given | 94.7 % | 23.00 |
| Level estimated, calibration photo available | 94.2 % | 22.24 |
| Level estimated, no calibration photo | 85.6 % | 19.46 |
| No calibration, levels 10–15 retrained for it | 97.1 % | – |

The exact level is found for 68 % of the photos, and most of the rest are one level off. Levels 0–2 are underestimated by 1–6 px because the blur is so small.

I also trained one general document model that never saw HDC data. It gives 86–100 % OCR accuracy on HDC levels 0–9 (photo shrunk 4×) and drops off after that. On real scanned forms and invoices it helps but doesn't solve it: OCR error on forms at radius 6 goes from 79 % to 28 %. Full numbers are in `blind/RESULTS_blind.md`.

## 10. Repo layout and dates

I worked on this from February to December 2026 and uploaded it here in one go, so the date in each commit message is when that part was last worked on.

| Folder | What it is | When |
|---|---|---|
| `architecture/` | first architecture diagrams | Feb |
| `uformer_and_first_pipeline/` | Uformer notebooks, first HDC pipeline for levels 0–4 | Mar |
| `dexined_edges/` | DexiNed edge maps on level 4 | Mar |
| `levels_5_9_kaggle/` | levels 5–9 notebook | Jul |
| `diffusion/` | diffusion model design and code | Oct |
| `levels_0_4_kaggle/` | levels 0–4 Kaggle run and level 4 outputs | Oct |
| `level5_pipeline/` | step by step level 5 pipeline | Nov |
| `hdc_unet_all_levels/`, `bundles/` | training script, restore script and weights for each level | Nov |
| `hdc_ocr_model/`, `ocr_ft/`, `meaningful_text/`, `nlp_line_length/` | OCR models, fine-tuning and language model tests | Nov |
| `HDC_review_results/` | results, settings and intermediate outputs per level | Nov |
| `pow2_experiment/`, `level15_decoding/`, `level15_gap/`, `tta_crossval/`, `intermediate_outputs/` | experiments after the review | Nov |
| `post_review/`, `docs/` | decks and write-ups | Nov |
| `blind/` | blind level, kernel and zoom estimation, general model, slides | Nov–Dec |

The big checkpoints and the raw dataset are not in the repo. Some level 10, 11 and 13 experiments were run on another machine and are not here yet.

## 11. Credits

- Dataset: Helsinki Deblur Challenge 2021, Finnish Inverse Problems Society (FIPS).
- The forward model + synthetic data + U-Net approach follows the winning entry by Trippe, Genzel, Macdonald and März, *Let's Enhance: A Deep Learning Approach to Extreme Deblurring of Text Images* ([code](https://github.com/theophil-trippe/HDC_TUBerlin_version_1)).

## 12. Future work
- Retrain level 15 starting from the level 16 model (60 % → expected > 70 %).
- Whole-line OCR re-ranking with the forward model plus a language prior for levels 17–19.
- A single model conditioned on the blur level, instead of one model per level.

