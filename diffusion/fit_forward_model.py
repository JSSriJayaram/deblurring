"""
Build forward_model_level{N}.pt for a level that doesn't have a fitted one
yet (level 5 first), by jointly optimizing the blur kernel AND K1/K2
against real pairs -- the same method already proven on levels 0-4 (their
.pt files carry 'iteration'/'loss' fields confirming they were fit this
way, not measured). The only difference here: the kernel is *initialized*
from the real PSF.tif calibration shot instead of from zero/noise, since we
now have one. That gives faster, more stable convergence without betting
the whole forward model on the PSF extraction being perfectly accurate (it
wasn't, when sanity-checked against the level-4 learned kernel -- see
DESIGN.md discussion). Optimization is still the ground truth; PSF is just
a head start.

Uses forward_model.fft_conv2d_same -- plain F.conv2d with a 101-200px+
kernel tries to allocate tens of GB (im2col blowup) and will OOM-kill the
process. Don't swap this back to F.conv2d.

Usage:
    python fit_forward_model.py --data_root /kaggle/working/data --level 5
"""
import argparse
import glob
import os

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

from forward_model import fft_conv2d_same


def kernel_init_from_psf(psf_path, size):
    """Best-effort kernel guess from a measured PSF shot, used only as an
    optimization starting point. This calibration rig's PSF photos are a
    DARK spot on a bright background (verified by eye), so the signal is a
    dip, not a peak -- has to be inverted before locating/cropping it.
    """
    psf = tifffile.imread(psf_path).astype(np.float32)
    psf = psf[::4, ::4]
    inverted = psf.max() - psf
    inverted = np.clip(inverted - np.percentile(inverted, 50), 0, None)

    cy, cx = np.unravel_index(np.argmax(inverted), inverted.shape)
    half = size // 2
    H, W = inverted.shape
    y0, y1 = max(0, cy - half), min(H, cy + half + 1)
    x0, x1 = max(0, cx - half), min(W, cx + half + 1)
    crop = inverted[y0:y1, x0:x1]
    crop = np.pad(crop, ((0, max(0, size - crop.shape[0])), (0, max(0, size - crop.shape[1]))))
    crop = crop[:size, :size]
    crop = crop / (crop.sum() + 1e-8)
    return torch.tensor(crop, dtype=torch.float32)


# kept for backwards compat with the earlier fixed-kernel notebook cell
def kernel_from_psf(psf_path, size, device):
    return kernel_init_from_psf(psf_path, size).to(device).view(1, 1, size, size)


def apply_forward(x, kernel_raw, K1, K2):
    """kernel_raw is the free optimization parameter; clamp+renormalize on
    every call so the kernel driving the loss is always non-negative and
    energy-preserving, the way a real blur kernel has to be."""
    kernel = kernel_raw.clamp(min=0)
    kernel = (kernel / (kernel.sum() + 1e-8)).view(1, 1, *kernel.shape[-2:])
    x_blur = fft_conv2d_same(x, kernel)
    H, W = x_blur.shape[-2:]
    gy, gx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=x.device),
        torch.linspace(-1, 1, W, device=x.device),
        indexing='ij',
    )
    r2 = gx ** 2 + gy ** 2
    factor = 1.0 + K1 * r2 + K2 * r2 ** 2
    grid = torch.stack([factor * gx, factor * gy], dim=-1).unsqueeze(0)
    return F.grid_sample(x_blur, grid, mode='bilinear', padding_mode='border', align_corners=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True, help='contains level_{N}/{blurred,focused,calib}')
    p.add_argument('--level', type=int, required=True)
    p.add_argument('--kernel_size', type=int, default=201)
    p.add_argument('--n_pairs', type=int, default=8, help='real pairs to fit against')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--font', default='Times', choices=['Times', 'Verdana'])
    p.add_argument('--out', default=None)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lvl_dir = os.path.join(args.data_root, f'level_{args.level}')
    calib_dir = os.path.join(lvl_dir, 'calib')

    psf_candidates = sorted(glob.glob(os.path.join(calib_dir, f'{args.font}_CAM02*_PSF.tif')))
    if not psf_candidates:
        psf_candidates = sorted(glob.glob(os.path.join(calib_dir, '*_CAM02*_PSF.tif')))
    assert psf_candidates, (
        f'no PSF.tif found under {calib_dir} -- run prepare_dataset.py --mode raw first'
    )
    kernel_init = kernel_init_from_psf(psf_candidates[0], args.kernel_size).to(device)
    print(f'kernel initialized from {os.path.basename(psf_candidates[0])}  shape={tuple(kernel_init.shape)}')

    blurred_dir = os.path.join(lvl_dir, 'blurred')
    focused_dir = os.path.join(lvl_dir, 'focused')
    files = sorted(f for f in os.listdir(blurred_dir) if f.endswith('.tif'))[:args.n_pairs]
    assert files, f'no blurred .tif files under {blurred_dir}'

    pairs = []
    for f in files:
        b = tifffile.imread(os.path.join(blurred_dir, f)).astype(np.float32)[::4, ::4] / 65535.0
        s = tifffile.imread(os.path.join(focused_dir, f)).astype(np.float32)[::4, ::4] / 65535.0
        h, w = min(b.shape[0], s.shape[0]), min(b.shape[1], s.shape[1])
        b, s = b[:h, :w], s[:h, :w]
        pairs.append((
            torch.tensor(s, device=device).view(1, 1, h, w),
            torch.tensor(b, device=device).view(1, 1, h, w),
        ))
    print(f'fitting kernel + K1/K2 jointly against {len(pairs)} real pairs ({args.font})')

    kernel_raw = kernel_init.clone().requires_grad_(True)
    K1 = torch.zeros(1, device=device, requires_grad=True)
    K2 = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([
        {'params': [kernel_raw], 'lr': 1e-3},
        {'params': [K1, K2], 'lr': 1e-2},
    ])

    for step in range(args.steps):
        opt.zero_grad()
        loss = sum(F.mse_loss(apply_forward(sharp, kernel_raw, K1, K2), blurry)
                   for sharp, blurry in pairs) / len(pairs)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == args.steps - 1:
            print(f'step {step:4d}: loss={loss.item():.6f}  K1={K1.item():.4f}  K2={K2.item():.4f}')

    final_kernel = kernel_raw.detach().clamp(min=0)
    final_kernel = (final_kernel / (final_kernel.sum() + 1e-8)).view(1, 1, args.kernel_size, args.kernel_size)

    out_path = args.out or os.path.join(args.data_root, f'forward_model_level{args.level}.pt')
    torch.save({
        'kernel': final_kernel.cpu(), 'K1': K1.item(), 'K2': K2.item(),
        'loss': loss.item(), 'iteration': args.steps,
        'kernel_init': 'measured_PSF',
    }, out_path)
    print(f'saved {out_path}')


if __name__ == '__main__':
    main()
