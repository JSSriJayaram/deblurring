"""
Run inference with a trained diffusion checkpoint, optionally with
physics-guided (DPS) sampling using the Phase-1 forward model, and
report PSNR/SSIM against ground truth the same way
evaluate_and_plot_all_levels() does in PROJ/LATEST.ipynb.

Usage:
    python sample_diffusion.py --level 5 --data_root G:\\jayaram\\data \
        --ckpt ./checkpoints/diffusion_level5_best.pt \
        --forward_model G:\\jayaram\\forward_model_level5.pt \
        --ddim_steps 50 --n_samples 10
"""
import argparse
import os
import numpy as np
import tifffile
import torch
from skimage.metrics import structural_similarity as ssim_fn

from diffusion_model import ConditionalUNet
from gaussian_diffusion import GaussianDiffusion
from forward_model import ForwardModel


def compute_metrics(deblurred, sharp):
    mse = np.mean((deblurred - sharp) ** 2)
    psnr = 20 * np.log10(1.0 / (np.sqrt(mse) + 1e-8))
    ssim_val = ssim_fn(deblurred, sharp, data_range=1.0)
    return psnr, ssim_val


def load_pair(blurred_dir, focused_dir, fname):
    b = tifffile.imread(os.path.join(blurred_dir, fname)).astype(np.float32)[::4, ::4] / 65535.0
    s = tifffile.imread(os.path.join(focused_dir, fname)).astype(np.float32)[::4, ::4] / 65535.0
    h, w = b.shape
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    bp = np.pad(b, ((0, ph), (0, pw)), mode='reflect')
    return bp, s, h, w


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--level', type=int, required=True)
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--forward_model', type=str, default=None,
                    help='path to forward_model_level{N}.pt for DPS guidance (optional)')
    p.add_argument('--guidance_scale', type=float, default=1.0)
    p.add_argument('--ddim_steps', type=int, default=50)
    p.add_argument('--n_samples', type=int, default=10)
    p.add_argument('--out_dir', type=str, default='./eval_out')
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location=device)
    model = ConditionalUNet().to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    diffusion = GaussianDiffusion(timesteps=ckpt.get('timesteps', 1000), device=device)
    fwd = ForwardModel(args.forward_model, device=device) if args.forward_model else None
    print(f"DPS guidance: {'ON' if fwd else 'OFF (plain conditional sampling)'}")

    blurred_dir = os.path.join(args.data_root, f'level_{args.level}', 'blurred')
    focused_dir = os.path.join(args.data_root, f'level_{args.level}', 'focused')
    files = sorted(f for f in os.listdir(blurred_dir) if f.endswith('.tif'))
    samples = [files[i] for i in np.linspace(0, len(files) - 1, args.n_samples, dtype=int)]

    psnrs, ssims = [], []
    for fname in samples:
        bp, s, h, w = load_pair(blurred_dir, focused_dir, fname)
        blurry_t = torch.tensor(bp, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        out = diffusion.p_sample_loop(
            model, blurry_t, shape=blurry_t.shape,
            forward_model=fwd, guidance_scale=args.guidance_scale,
            ddim_steps=args.ddim_steps,
        )
        deblurred = out.squeeze().cpu().numpy()[:h, :w]
        psnr, ssim_v = compute_metrics(np.clip(deblurred, 0, 1), s)
        psnrs.append(psnr)
        ssims.append(ssim_v)
        print(f"{fname}: PSNR={psnr:.2f}dB SSIM={ssim_v:.4f}")

        tifffile.imwrite(
            os.path.join(args.out_dir, f'level{args.level}_{fname.replace(".tif","")}_deblurred.tif'),
            (np.clip(deblurred, 0, 1) * 65535).astype(np.uint16),
        )

    print(f"\nLevel {args.level} avg: PSNR={np.mean(psnrs):.2f}dB SSIM={np.mean(ssims):.4f}")


if __name__ == '__main__':
    main()
