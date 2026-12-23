import math, torch, torch.nn as nn, torch.nn.functional as F
def disk_kernel(r, ell=1.0, ang=0.0, soft=0.0, size=None):
    n = size or (2 * int(math.ceil(r * 1.15 + 3 * soft + 2)) + 1); c = n // 2; ss = 4
    g = (torch.arange(n * ss, dtype=torch.float32) + 0.5) / ss - n / 2; yy, xx = torch.meshgrid(g, g, indexing='ij')  # centred on the middle pixel
    ca, sa = math.cos(ang), math.sin(ang); u = (xx * ca + yy * sa) / ell; v = (-xx * sa + yy * ca) * ell
    k = ((u ** 2 + v ** 2) <= r ** 2).float(); k = F.avg_pool2d(k[None, None], ss)[0, 0]
    if soft > 0.3:
        t = torch.arange(-int(3 * soft), int(3 * soft) + 1, dtype=torch.float32); gk = torch.exp(-t ** 2 / (2 * soft ** 2)); gk /= gk.sum()
        k = F.conv2d(F.conv2d(k[None, None], gk.view(1, 1, 1, -1), padding=(0, len(t) // 2)), gk.view(1, 1, -1, 1), padding=(len(t) // 2, 0))[0, 0]
    return k / k.sum()
def fft_conv(x, k):  # x: B,1,H,W ; k: kh,kw (odd) ; reflect padding, same size
    p = k.shape[-1] // 2; xp = F.pad(x, (p, p, p, p), mode='reflect'); H, W = xp.shape[-2:]
    y = torch.fft.irfft2(torch.fft.rfft2(xp) * torch.fft.rfft2(k.to(x.device), s=(H, W)), s=(H, W))
    return y[..., 2 * p:2 * p + x.shape[-2], 2 * p:2 * p + x.shape[-1]]
def wiener(y, r, nsr=1e-2):
    k = disk_kernel(max(r, 0.5)).to(y.device); p = k.shape[-1] // 2 + 8
    yp = F.pad(y, (p, p, p, p), mode='reflect'); H, W = yp.shape[-2:]
    kp = torch.zeros(H, W, device=y.device); kp[:k.shape[0], :k.shape[1]] = k; kp = torch.roll(kp, (-(k.shape[0] // 2), -(k.shape[1] // 2)), (0, 1))
    K = torch.fft.rfft2(kp); X = torch.fft.rfft2(yp) * torch.conj(K) / (K.abs() ** 2 + nsr)
    return torch.fft.irfft2(X, s=(H, W))[..., p:-p, p:-p]
class CB(nn.Sequential):
    def __init__(s, a, b): super().__init__(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.LeakyReLU(0.1, True), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.LeakyReLU(0.1, True))
class UNet(nn.Module):
    def __init__(s, cin=4, b=32):
        super().__init__(); ch = [b, 2 * b, 4 * b, 8 * b, 8 * b, 8 * b]
        s.enc = nn.ModuleList([CB(cin if i == 0 else ch[i - 1], ch[i]) for i in range(6)])
        s.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(5)])
        s.dec = nn.ModuleList([CB(2 * ch[i], ch[i]) for i in range(5)]); s.o = nn.Conv2d(b, 1, 1)
    def forward(s, x):
        H, W = x.shape[-2:]; m = 32; x = F.pad(x, (0, (-W) % m, 0, (-H) % m), mode='reflect'); f = []
        for i, e in enumerate(s.enc): x = e(x if i == 0 else F.max_pool2d(x, 2)); f.append(x)
        for i in reversed(range(5)): x = s.dec[i](torch.cat([s.up[i](x), f[i]], 1))
        return s.o(x)[..., :H, :W]
def net_input(y, r_hat):
    med = y.flatten(1).median(1).values.view(-1, 1, 1, 1); yc = y - med
    w1 = wiener(yc, r_hat, 1e-2).clamp(-1.5, 1.5); w2 = wiener(yc, r_hat, 1e-3).clamp(-1.5, 1.5)
    rm = torch.full_like(y, math.log(max(r_hat, 1)) / math.log(180))
    return torch.cat([yc, w1, w2, rm], 1), med
