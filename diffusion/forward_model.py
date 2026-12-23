"""
Loads the physics-informed forward (blur) model already fit in Phase 1
(forward_model_level{N}.pt) and applies it exactly as PROJ/LATEST.ipynb does:
    blurry = distort( conv2d(sharp, kernel) ) + noise

This is the known degradation operator A(x). The diffusion sampler uses it
to pull each denoising step back toward consistency with the real blurry
observation, instead of hoping a black-box network learns A implicitly.

Blur kernels here are large (101x101 up to 201x201+, see paprs/forward_model_
level{0-4}.pt). Plain F.conv2d on a kernel that size uses an im2col-style
algorithm whose memory scales with kernel_area * output_area -- for a
201x201 kernel on a ~365x590 image that's on the order of tens of GB, and it
*will* OOM-kill the process (confirmed the hard way). fft_conv2d_same below
computes the identical cross-correlation via FFT instead -- O(image_size),
same numerical result (verified against F.conv2d to ~1e-5 on a small kernel
where the direct call is actually safe to run), a few hundred MB regardless
of kernel size. Always use this for kernels past roughly 30x30.
"""
import torch
import torch.nn.functional as F


def fft_conv2d_same(x, kernel):
    """Cross-correlation of x with kernel (matches F.conv2d(x, kernel,
    padding=kernel_size//2) exactly, same output size), computed via FFT so
    memory doesn't scale with kernel_size. kernel must have odd H and W.
    x: [B,1,H,W], kernel: [1,1,Kh,Kw].
    """
    H, W = x.shape[-2:]
    Kh, Kw = kernel.shape[-2:]
    # FFT multiplication performs true convolution (kernel gets flipped);
    # flipping it first cancels that out, leaving cross-correlation -- what
    # F.conv2d actually computes and what the existing fitted checkpoints
    # (forward_model_level{N}.pt) were produced against.
    k_flipped = torch.flip(kernel, dims=[-2, -1]).to(dtype=x.dtype, device=x.device)
    full_h, full_w = H + Kh - 1, W + Kw - 1
    X = torch.fft.rfft2(x, s=(full_h, full_w))
    K = torch.fft.rfft2(k_flipped, s=(full_h, full_w))
    full = torch.fft.irfft2(X * K, s=(full_h, full_w))
    pad_h, pad_w = Kh // 2, Kw // 2
    return full[..., pad_h:pad_h + H, pad_w:pad_w + W]


class ForwardModel:
    def __init__(self, ckpt_path, device='cuda'):
        ckpt = torch.load(ckpt_path, map_location=device)
        self.kernel = ckpt['kernel'].to(device)
        self.K1 = torch.tensor(float(ckpt['K1']), device=device)
        self.K2 = torch.tensor(float(ckpt['K2']), device=device)
        self.device = device

    def apply(self, x):
        """x: [B,1,H,W] sharp image in [0,1] -> simulated blurry image."""
        x_blur = fft_conv2d_same(x, self.kernel)
        H, W = x_blur.shape[-2:]
        gy, gx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=self.device),
            torch.linspace(-1, 1, W, device=self.device),
            indexing='ij'
        )
        r2 = gx ** 2 + gy ** 2
        factor = 1.0 + self.K1 * r2 + self.K2 * r2 ** 2
        grid = torch.stack([factor * gx, factor * gy], dim=-1).unsqueeze(0)
        grid = grid.expand(x_blur.shape[0], -1, -1, -1)
        return F.grid_sample(x_blur, grid, mode='bilinear',
                              padding_mode='border', align_corners=True)
