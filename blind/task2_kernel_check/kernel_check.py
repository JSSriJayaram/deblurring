"""Task 2: take a sharp image, blur it with a KNOWN kernel, estimate the kernel, compare with the truth.
(a) non-blind estimation (our training method: closed-form regularised least squares from a sharp/blurred pair)
(b) blind estimation (only the blurred image): disk radius from the power spectrum (blindpsf.py)
Kernels: ideal disks of known radius, and the real fitted HDC kernels of several levels. Noise sigma = 0.01."""
import sys, glob, json, numpy as np
sys.path.insert(0, '/Users/apple/Documents/final/blind/lib'); import blindpsf as B
import torch
from PIL import Image
D = '/Users/apple/Documents/final/HDC_review_results/01_sample43_times_all_levels'; OUT = '/Users/apple/Documents/final/blind/task2_kernel_check'
K = 701; rng = np.random.default_rng(0)
def disk(r):
    y, x = np.mgrid[:K, :K] - K // 2; d = (np.hypot(y, x) <= r).astype(np.float64); return d / d.sum()
def real_kernel(path):
    k = torch.load(path, map_location='cpu', weights_only=False)['kernel'].float().numpy().astype(np.float64); k = np.clip(k, 0, None); return k / k.sum()
def conv(img, k):  # 'same' convolution via FFT with reflect padding
    p = K // 2; a = np.pad(img, p, mode='reflect'); H, W = a.shape
    F = np.fft.rfft2(a) * np.fft.rfft2(k, s=(H, W)); y = np.fft.irfft2(F, s=(H, W))
    return y[2 * p:2 * p + img.shape[0], 2 * p:2 * p + img.shape[1]]
def est_kernel(pairs, lam=3.0, t=0.2):
    """Closed-form regularised least squares over several sharp/blurred pairs (as in training):
    K = sum conj(S) B / (sum |S|^2 + lam * mean), Hann window against border effects, then non-negativity
    and removal of values below t * peak (noise), renormalised to sum 1. lam, t fixed on a pilot run."""
    num = 0; den = 0
    for s, b in pairs:
        s = s - s.mean(); b = b - b.mean(); w = np.outer(np.hanning(s.shape[0]), np.hanning(s.shape[1]))
        S = np.fft.rfft2(s * w); Bf = np.fft.rfft2(b * w); num = num + np.conj(S) * Bf; den = den + np.abs(S) ** 2
    H, W = s.shape; k = np.fft.fftshift(np.fft.irfft2(num / (den + lam * den.mean()), s=(H, W)))
    cy, cx = H // 2, W // 2; k = k[cy - K // 2:cy + K // 2 + 1, cx - K // 2:cx + K // 2 + 1]; k = np.clip(k, 0, None)
    k = np.where(k > t * k.max(), k, 0); return k / k.sum()
def disk_radius(k):
    y, x = np.mgrid[:K, :K]; cy, cx = (k * y).sum(), (k * x).sum(); r = np.hypot(y - cy, x - cx)
    return min(np.arange(1, 340, 0.5), key=lambda R: ((k - (r <= R) / max(1, (r <= R).sum())) ** 2).sum())
L = lambda p: np.asarray(Image.open(p), np.float64) / 255
levels = sorted(int(p.split('_')[-1]) for p in glob.glob(f'{D}/level_??'))
sharp = {l: L(f'{D}/level_{l:02d}/1_gt_sharp.png') for l in levels}
kernels = {f'disk r={r}': disk(r) for r in [5, 10, 20, 40, 80, 120, 160, 200, 240]}
for l, p in [(3, 'hdc_unet_all_levels/bundles/level_03'), (7, 'hdc_unet_all_levels/bundles/level_07'), (12, 'hdc_unet_all_levels/bundles/level_12'), (15, 'hdc_unet_all_levels/bundles/level_15'), (19, 'bundles/level_19_curriculum')]:
    kernels[f'HDC level {l} kernel'] = real_kernel(f'/Users/apple/Documents/final/{p}/forward.pt')
test_imgs = [0, 5, 9, 14, 17]  # sharp photos used as the unknown scenes
prior_imgs = [l for l in levels if l not in test_imgs][:6]
pf, pP = B.sharp_prior([sharp[l] for l in prior_imgs])
rows = []; examples = {}
for name, k in kernels.items():
    r_true = disk_radius(k)
    pairs = [(sharp[i], conv(sharp[i], k) + rng.normal(0, 0.01, sharp[i].shape)) for i in test_imgs]
    kh = est_kernel(pairs); rel = float(np.linalg.norm(kh - k) / np.linalg.norm(k))
    clean = [conv(s, k) for s, _ in pairs]; psnr = float(np.mean([10 * np.log10(1 / np.mean((conv(s, kh) - c) ** 2)) for (s, _), c in zip(pairs, clean)]))
    rb = [float(B.estimate_radius(b, pf, pP)[0]) for _, b in pairs]
    rows.append(dict(kernel=name, r_true=float(r_true), r_nonblind=float(disk_radius(kh)), rel_err=rel, reblur_psnr_vs_clean=psnr, r_blind=rb, r_blind_mean=float(np.mean(rb))))
    examples[name] = (k, kh, pairs[0][1]); print(rows[-1], flush=True)
json.dump(rows, open(f'{OUT}/kernel_check.json', 'w'), indent=1)
np.savez_compressed(f'{OUT}/examples.npz', **{n.replace(' ', '_').replace('=', ''): np.stack([e[0], e[1]]) for n, e in examples.items()})
