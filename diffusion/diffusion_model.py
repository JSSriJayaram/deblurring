"""
Conditional noise-predictor U-Net for the deblurring diffusion model.

Same DoubleConv/Down/Up/GroupNorm building blocks as the existing
PROJ/LATEST.ipynb UNet (depth 5, GroupNorm(8) for small-batch stability),
so anyone who already knows that codebase recognizes this immediately.
Two additions on top of the plain U-Net:
  1. A sinusoidal timestep embedding (FiLM-style, added into every block)
     so the network knows how noisy its input currently is.
  2. The blurry image is concatenated as a second input channel, so the
     network is predicting "the noise standing between a candidate sharp
     image and the real one, given what we observed" rather than predicting
     an unconditional natural image.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / half
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimeMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            SinusoidalTimeEmbedding(dim),
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim * 4),
        )

    def forward(self, t):
        return self.net(t)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.block1 = nn.Sequential(
            # min(8, in_ch): the very first block sees 2 channels (noisy
            # candidate + blurry hint) -- GroupNorm(8, 2) is invalid (8
            # doesn't divide 2), confirmed by an actual crash on Kaggle.
            # Every other in_ch in this network is a multiple of 32, so
            # this only changes behavior for that first block.
            nn.GroupNorm(min(8, in_ch), in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.block1(x)
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.res = ResBlock(in_ch, out_ch, time_dim)

    def forward(self, x, t_emb):
        return self.res(self.pool(x), t_emb)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.res = ResBlock(in_ch, out_ch, time_dim)

    def forward(self, x, skip, t_emb):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=True)
        return self.res(torch.cat([skip, x], dim=1), t_emb)


class ConditionalUNet(nn.Module):
    """
    Input:  [B, 2, H, W]  (channel 0 = noisy sharp estimate x_t, channel 1 = blurry conditioning image)
    Output: [B, 1, H, W]  predicted noise eps
    """
    def __init__(self, base=32, time_dim=128):
        super().__init__()
        self.time_mlp = TimeMLP(time_dim)
        td = time_dim * 4

        self.inc = ResBlock(2, base, td)
        self.d1 = Down(base, base * 2, td)
        self.d2 = Down(base * 2, base * 4, td)
        self.d3 = Down(base * 4, base * 8, td)
        self.d4 = Down(base * 8, base * 16, td)

        self.btn = ResBlock(base * 16, base * 16, td)

        # Skip connections pair each decoder stage with the SAME-resolution
        # encoder stage (x4, x3, x2, x1) -- not x5, which is already the
        # bottleneck's own input. The previous version paired u4 with x5
        # (identical resolution to the bottleneck), which made Up.forward's
        # shape-mismatch fallback silently re-downsample the upsampled
        # bottleneck output back to its starting size -- net effect: one
        # upsample stage was cancelled out, x1 (the finest encoder features)
        # was never used at all, and a 256x256 input came back as 128x128
        # (confirmed by an actual shape-mismatch crash in training_loss on
        # a real run). These in_ch values match the corrected pairing.
        self.u4 = Up(base * 16 + base * 8, base * 8, td)
        self.u3 = Up(base * 8 + base * 4, base * 4, td)
        self.u2 = Up(base * 4 + base * 2, base * 2, td)
        self.u1 = Up(base * 2 + base * 1, base, td)

        self.outc = nn.Sequential(
            nn.GroupNorm(8, base), nn.SiLU(),
            nn.Conv2d(base, 1, 1),
        )

    def forward(self, x_t, blurry, t):
        t_emb = self.time_mlp(t)
        x = torch.cat([x_t, blurry], dim=1)

        x1 = self.inc(x, t_emb)
        x2 = self.d1(x1, t_emb)
        x3 = self.d2(x2, t_emb)
        x4 = self.d3(x3, t_emb)
        x5 = self.d4(x4, t_emb)

        xb = self.btn(x5, t_emb)

        x = self.u4(xb, x4, t_emb)
        x = self.u3(x, x3, t_emb)
        x = self.u2(x, x2, t_emb)
        x = self.u1(x, x1, t_emb)
        return self.outc(x)
