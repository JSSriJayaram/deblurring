# Our HDC level-12 text recognisers (CRNN / bidirectional Mamba + CTC). Usage:
#   import ocr_lib as O; m = O.load('crnn_robust.pt', 'crnn'); O.read(m, ink)  # ink = background - image (float, >=0)
import json, math
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage
LH, WMAX = 64, 640
CHARS = json.loads((Path(__file__).parent / 'charset.json').read_text())
def segment(ink, n=3):
    sm = ndimage.gaussian_filter(ink, 3); prof = sm.sum(1); prof = ndimage.uniform_filter1d(prof, 9)
    on = prof > 0.2 * prof.max(); runs = []; y = 0
    while y < len(on):
        if on[y]:
            y0 = y
            while y < len(on) and on[y]: y += 1
            runs.append([y0, y])
        y += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < 12: merged[-1][1] = r[1]
        else: merged.append(r)
    merged = [r for r in merged if r[1] - r[0] > 15]
    if len(merged) > n: merged = sorted(sorted(merged, key=lambda r: -prof[r[0]:r[1]].sum())[:n])
    if len(merged) != n:
        ys = np.nonzero(on)[0]; a, b = (ys.min(), ys.max()) if len(ys) else (0, len(on)); e = np.linspace(a, b, n + 1).astype(int)
        merged = [[e[i], e[i + 1]] for i in range(n)]
    out = []
    for y0, y1 in merged:
        h = y1 - y0; m = int(0.35 * h); ya, yb = max(0, y0 - m), min(ink.shape[0], y1 + m)
        col = sm[ya:yb].sum(0); xs = np.nonzero(col > 0.08 * col.max())[0]
        xa, xb = (max(0, xs.min() - 25), min(ink.shape[1], xs.max() + 25)) if len(xs) else (0, ink.shape[1])
        out.append(ink[ya:yb, xa:xb])
    return out
def norm_line(c):
    c = np.clip(c / max(np.percentile(c, 99.5), 1e-3), 0, 1).astype(np.float32); return c
def to_tensor(c, wj=1.0):
    h, w = c.shape; nw = int(max(16, min(WMAX, round(w * LH / h * wj))))
    t = F.interpolate(torch.from_numpy(c)[None, None], size=(LH, nw), mode='bilinear', align_corners=False)[0]
    pad = torch.zeros(1, LH, WMAX); pad[..., :nw] = t; return pad, nw

def cbr(a, b): return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
class Backbone(nn.Module):  # 1x64xW -> (W/4) x D
    def __init__(s, d=384):
        super().__init__()
        s.f = nn.Sequential(*cbr(1, 64), nn.MaxPool2d(2), *cbr(64, 128), nn.MaxPool2d(2), *cbr(128, 256), *cbr(256, 256), nn.MaxPool2d((2, 1)),
                            *cbr(256, 384), *cbr(384, 384), nn.MaxPool2d((2, 1)), nn.Conv2d(384, d, (4, 1)), nn.BatchNorm2d(d), nn.ReLU(inplace=True), nn.Dropout(0.1))
    def forward(s, x): return s.f(x)[:, :, 0].transpose(1, 2)  # B, T, D
class Mamba(nn.Module):
    """Mamba selective state-space block (input-dependent dt, B, C), computed with the chunked
    state-space-duality scan of Mamba-2 (scalar decay per channel): exact recurrence, ~20x fewer Python steps."""
    def __init__(s, d, n=16, expand=2, kconv=4, Q=8):
        super().__init__(); di = expand * d; s.di, s.n, s.Q = di, n, Q; s.r = math.ceil(d / 16)
        s.inp = nn.Linear(d, 2 * di, bias=False); s.conv = nn.Conv1d(di, di, kconv, groups=di, padding=kconv - 1)
        s.xp = nn.Linear(di, s.r + 2 * n, bias=False); s.dtp = nn.Linear(s.r, di)
        dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)); s.dtp.bias.data = dt + torch.log(-torch.expm1(-dt))
        s.A_log = nn.Parameter(torch.log(torch.rand(di) * 15 + 1)); s.D = nn.Parameter(torch.ones(di))
        s.out = nn.Linear(di, d, bias=False)
    def forward(s, x):
        Bsz, T, _ = x.shape; xz = s.inp(x); xi, z = xz.chunk(2, -1)
        xi = F.silu(s.conv(xi.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, Bm, Cm = s.xp(xi).split([s.r, s.n, s.n], -1)
        with torch.autocast('cuda', enabled=False):
            dt = F.softplus(s.dtp(dt.float())); A = -torch.exp(s.A_log.float()); xf = xi.float(); Q = s.Q
            pad = (-T) % Q; nc = (T + pad) // Q
            def ch(t): return F.pad(t, (0, 0, 0, pad)).view(Bsz, nc, Q, t.shape[-1])
            a = ch(dt * A); xdt = ch(xf * dt); Bc = ch(Bm.float()); Cc = ch(Cm.float())
            cum = a.cumsum(2)                                                              # B,nc,Q,di
            seg = cum[:, :, :, None, :] - cum[:, :, None, :, :]                            # t,s
            mask = torch.tril(torch.ones(Q, Q, device=x.device, dtype=torch.bool))[None, None, :, :, None]
            Lm = torch.exp(seg.masked_fill(~mask, -1e4))
            G = torch.einsum('bctn,bcsn->bcts', Cc, Bc)
            y = torch.einsum('bctsd,bcts,bcsd->bctd', Lm, G, xdt)                         # within-chunk
            dec = torch.exp(cum[:, :, -1:, :] - cum)                                       # decay to chunk end
            S = torch.einsum('bcsd,bcsn,bcsd->bcdn', dec, Bc, xdt)
            h = torch.zeros(Bsz, s.di, s.n, device=x.device); hs = []
            for c in range(nc):
                hs.append(h); h = torch.exp(cum[:, c, -1])[..., None] * h + S[:, c]
            Hp = torch.stack(hs, 1)                                                        # state entering each chunk
            y = y + torch.einsum('bctn,bcdn->bctd', Cc, Hp) * torch.exp(cum)
            y = y.reshape(Bsz, nc * Q, s.di)[:, :T] + xf * s.D
        return s.out(y.to(x.dtype) * F.silu(z))
class BiMambaBlock(nn.Module):  # forward + reversed scan (Vision-Mamba style), shared weights, residual + LayerNorm
    def __init__(s, d):
        super().__init__(); s.n = nn.LayerNorm(d); s.m = Mamba(d); s.mix = nn.Linear(2 * d, d)
    def forward(s, x):
        h = s.n(x); y = s.m(torch.cat([h, h.flip(1)], 0)); f, b = y.chunk(2, 0); return x + s.mix(torch.cat([f, b.flip(1)], -1))
class Recog(nn.Module):
    def __init__(s, kind, ncls):
        super().__init__(); s.kind = kind; s.bb = Backbone(384)
        if kind == 'crnn': s.seq = nn.LSTM(384, 256, 2, bidirectional=True, batch_first=True, dropout=0.1); s.head = nn.Linear(512, ncls)
        else: s.proj = nn.Linear(384, 256); s.seq = nn.Sequential(*[BiMambaBlock(256) for _ in range(4)]); s.nf = nn.LayerNorm(256); s.head = nn.Linear(256, ncls)
    def forward(s, x):
        f = s.bb(x)
        if s.kind == 'crnn': f, _ = s.seq(f)
        else: f = s.nf(s.seq(s.proj(f)))
        return s.head(f)  # B, T, C

def decode(logits, w):
    out = []
    for lg, n in zip(logits.argmax(-1).cpu().numpy(), w):
        prev, s = 0, []
        for i in lg[:max(1, int(math.ceil(n / 4)))]:
            if i != prev and i != 0: s.append(CHARS[i - 1])
            prev = i
        out.append(''.join(s))
    return out

def load(path, kind, dev='cpu'):
    m = Recog(kind, len(CHARS) + 1); m.load_state_dict(torch.load(path, map_location=dev)); return m.to(dev).eval()
@torch.no_grad()
def read(model, ink):
    xs, ws = zip(*[to_tensor(norm_line(c)) for c in segment(ink)]); dev = next(model.parameters()).device
    return ' '.join(decode(model(torch.stack(xs).to(dev)).float(), ws))

def estimate_background(img):
    """Paper brightness without the text: grey closing (removes dark strokes) on a 4x-downsampled image."""
    small = img[::4, ::4]; bg = ndimage.grey_closing(small, size=(31, 31)); bg = ndimage.uniform_filter(bg, 9)
    return np.kron(bg, np.ones((4, 4), np.float32))[:img.shape[0], :img.shape[1]]
def read_file(model, path, background=None):
    """Read text from an image file (dark text on light paper). background: optional image/path of the empty paper."""
    from PIL import Image
    img = np.asarray(Image.open(path), dtype=np.float32)
    if img.ndim == 3: img = img[..., :3].mean(-1)
    img = img / (65535.0 if img.max() > 255 else 255.0)
    if background is None: bg = estimate_background(img)
    else:
        bg = np.asarray(Image.open(background), np.float32) if isinstance(background, (str, Path)) else np.asarray(background, np.float32)
        if bg.ndim == 3: bg = bg[..., :3].mean(-1)
        bg = bg / (65535.0 if bg.max() > 255 else 255.0); bg = ndimage.median_filter(bg, size=61)
    return read(model, np.clip(bg - img, 0, None))
