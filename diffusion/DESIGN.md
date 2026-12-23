# Diffusion-based deblurring — design notes

## Why diffusion, mapped onto what my guide said

My guide's framing — "blur scatters pixel energy from the center outward
to the edges, so we need to accumulate it back to get the clear image" —
is a description of the deconvolution problem, and it also happens to be a
near-literal description of how a reverse diffusion sampler works: it
starts from pure noise and, over many small steps, nudges the image back
toward something plausible and consistent with what was observed. Each
step "accumulates" a bit more structure.

Two ways to build that here:

1. **Plain conditional DDPM.** Train a noise-predicting U-Net that's told
   the blurry image (as an extra input channel) and learns to denoise
   toward the matching sharp image. This is the standard approach (same
   idea as SR3 / Palette for image restoration).
2. **Physics-guided sampling (Diffusion Posterior Sampling, DPS).** I
   already *know* the degradation operator — Phase 1 fit a real blur
   kernel and radial-distortion coefficients (K1, K2) per level
   (`forward_model_level{N}.pt`). At each reverse-diffusion step, instead
   of trusting the network alone, we pass its current best guess at the
   sharp image back through that known operator, compare it to the real
   blurry observation, and nudge the sample to reduce that mismatch. This
   is strictly more informed than (1) because it reuses the physics I
   already validated (the forward-model validation plots on the pendrive
   show this is solid through level 9), rather than asking a diffusion
   model to re-learn the degradation from a handful of real pairs — the
   same overfitting risk that drove the synthetic-data strategy in the
   existing U-Net pipeline.

This repo implements both; `forward_model=None` in `sample_diffusion.py`
gives (1), passing `--forward_model forward_model_level{N}.pt` gives (2). Start with (2) — it's the one that actually uses what's
distinctive about this project.

## Files

- `forward_model.py` — loads `forward_model_level{N}.pt` and replays the
  exact operator from `PROJ/LATEST.ipynb` (`conv2d` with the fitted
  kernel, then radial distortion with K1/K2). Used only at sampling time
  for DPS guidance, not for training.
- `diffusion_model.py` — `ConditionalUNet`, a depth-5 U-Net with
  GroupNorm(8) (same choice as the existing U-Net, for small-batch
  stability) plus a sinusoidal timestep embedding. Input is the noisy
  candidate sharp image concatenated with the blurry conditioning image.
- `gaussian_diffusion.py` — cosine beta schedule, training loss
  (standard epsilon-prediction MSE), and `p_sample_loop`, which does
  DDPM/DDIM reverse sampling with the optional DPS gradient correction
  described above.
- `dataset.py` — `HDCDiffusionDataset`, same real-pair loading /
  quarter-res decimation / random-crop pattern as `HDCDataset` in the
  existing notebook, parametrized by level so it works for 5 and 7 (or
  any level) once the data is in place.
- `train_diffusion.py`, `sample_diffusion.py` — CLI entry points.

## Data layout expected

```
<data_root>/level_5/blurred/*.tif
<data_root>/level_5/focused/*.tif
<data_root>/level_7/blurred/*.tif
<data_root>/level_7/focused/*.tif
```

Point `--data_root` at wherever the level-5/7 dataset lands (expected
under `G:\jayaram` on the MSI box once it's downloaded).

## Kernel size note (carried over from the project doc's own roadmap)

The existing roadmap already flags that higher blur levels need bigger
fitted kernels (201x201 for level 5, 301x301 for level 7, vs 101x101 used
for levels 0-4). That's a Phase-1 (forward model fitting) concern, not a
diffusion-model concern — if `forward_model_level5.pt` /
`forward_model_level7.pt` don't exist yet at the right kernel size, fit
those first using the same forward-model-estimation code as levels 0-4,
just with the bigger kernel. This diffusion pipeline consumes whatever
`.pt` comes out of that step unchanged.

## Training

```bash
python train_diffusion.py --level 5 --data_root G:\jayaram\data --epochs 200
python train_diffusion.py --level 7 --data_root G:\jayaram\data --epochs 200
```

~25M-ish parameter range (comparable to the existing U-Net), batch size 4,
256x256 patches — same memory footprint class as the existing pipeline,
should fit comfortably on the MSI's GPU.

## Sampling / evaluation

```bash
python sample_diffusion.py --level 5 --data_root G:\jayaram\data \
    --ckpt checkpoints\diffusion_level5_best.pt \
    --forward_model G:\jayaram\forward_model_level5.pt \
    --ddim_steps 50 --n_samples 10
```

Reports PSNR/SSIM the same way as `evaluate_and_plot_all_levels()` in the
notebook, and writes deblurred `.tif` outputs to `--out_dir`.

`--ddim_steps 50` subsamples the 1000-step schedule for much faster
inference (DDIM-style striding) — full 1000-step sampling works too
(omit the flag) but is much slower for not much quality gain once the
model has converged.

## Open question for my guide / before training for real

Images here are narrow-range grayscale text on a near-uniform background
(pixel values mostly 0.80-0.95, per the project doc's background
estimate), not full-dynamic-range natural photos. Standard DDPM scales
the clean image to [-1, 1] so that at t=T the forward process actually
reaches ~unit Gaussian noise. This implementation intentionally keeps
everything in [0, 1] instead, to match `forward_model.py` and the rest of
the pipeline's conventions exactly — worth watching during training: if
the loss plateaus oddly early, that's the first thing to revisit (switch
`dataset.py` and the sampling clamp to a [-1, 1] convention).
