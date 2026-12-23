import sys, os, glob, json, math, random, re, time, subprocess
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
T0 = time.time(); OUT = Path('/kaggle/working'); (OUT / 'figs').mkdir(exist_ok=True); DEV = torch.device('cuda'); RES = {}
def log(*a): print(f'{time.time() - T0:7.0f}s', *a, flush=True)
P = Path(glob.glob('/kaggle/input/**/universal_v3.pt', recursive=True)[0]).parent; sys.path.insert(0, str(P)); import blindpsf as B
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
net = UNet().to(DEV); net.load_state_dict(torch.load(P / 'universal_v3.pt', map_location='cpu')); net.eval()
@torch.no_grad()
def restore(y, r):
    inp, med = net_input(y, r); return (net(inp) + med).clamp(0, 1)
def psnr(a, b): return float(10 * torch.log10(1 / ((a - b) ** 2).mean()))
def cer(a, b):
    a, b = ' '.join(a.split()), ' '.join(b.split())
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y_ in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y_))
        d = q
    return d[-1] / max(1, len(b))
def tess(img):
    if not HAVE_TESS: return ''
    a = (img[0, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8); return pytesseract.image_to_string(Image.fromarray(a), config='--psm 6')
def evaluate(name, pages, radii):
    rows = []
    for n, (x, ref, pid) in enumerate(pages):
        x = x.to(DEV)
        for r in radii:
            y = fft_conv(x, disk_kernel(r)) + torch.randn_like(x) * 0.01; rh = blind_r(y); o = restore(y, rh); w = (wiener(y - y.median(), rh, 1e-3) + y.median()).clamp(0, 1)
            rows.append(dict(id=pid, r=r, r_hat=rh, psnr_blur=psnr(y.clamp(0, 1), x), psnr_wiener=psnr(w, x), psnr_net=psnr(o, x), cer_blur=min(1, cer(tess(y.clamp(0, 1)), ref)), cer_wiener=min(1, cer(tess(w), ref)), cer_net=min(1, cer(tess(o), ref)), cer_net_true_r=min(1, cer(tess(restore(y, r)), ref))))
            if n < 2:
                fig, ax = plt.subplots(1, 3, figsize=(21, 6.5)); sl = (slice(150, 650), slice(100, 800))
                for a_, im_, t_ in zip(ax, (x, y, o), ('original', f'blurred, true r = {r} px', f'our output, blind r = {rh:.1f} px')): a_.imshow(im_[0, 0].cpu().numpy()[sl], cmap='gray', vmin=0, vmax=1); a_.set_title(t_, fontsize=16); a_.axis('off')
                plt.tight_layout(); plt.savefig(OUT / 'figs' / f'{name}_{n}_r{r}.png', dpi=70); plt.close()
    for r in radii: g = [q for q in rows if q['r'] == r]; log(name, r, {k: round(float(np.mean([q[k] for q in g])), 3) for k in g[0] if k not in ('id', 'r')})
    RES[name] = rows; json.dump(RES, open(OUT / 'universal.json', 'w'), indent=1)
def real(fs, n):
    out = []
    for f in fs:
        im = Image.open(f).convert('L'); z = 2 if max(im.size) < 1500 else 1; im = im.resize((im.width * z, im.height * z), Image.BICUBIC); im.thumbnail((2000, 2000)); x = torch.from_numpy(np.asarray(im, np.float32) / 255)[None, None].clamp(0, 1) * .85 + .05; ref = tess(x)
        if len(ref.split()) > 30: out.append((x, ref, Path(f).name))
        if len(out) == n: break
    return out

sys.path.insert(0, str(Path(glob.glob('/kaggle/input/**/scale.py', recursive=True)[0]).parent)); import hdc_restore as R, ocr_lib as O
OC = O.load(Path(O.__file__).parent / 'crnn_robust.pt', 'crnn', DEV); t0 = sorted(p for p in glob.glob('/kaggle/input/**/step0/*/CAM01/*sample_*.tif', recursive=True) if '/._' not in p)[:12]
hf, hP = B.sharp_prior([R.load(p)[0, 0].numpy().astype(np.float64) for p in t0]); H = []
for L in range(16):
    pbp = sorted((p for p in glob.glob(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif', recursive=True) if '/._' not in p), key=len)[0]; tb = Path(pbp).parent; ts = Path(str(tb).replace('CAM02_blurred', 'CAM01_focused'))
    for p in sorted(q for q in tb.glob(f'*Step_{L}_*sample_*.tif') if not q.name.startswith('._')):
        b = R.load(p); tx = ' '.join((ts / p.name).with_suffix('.txt').read_text(errors='ignore').split()); r = float(B.estimate_radius(b[0, 0].numpy().astype(np.float64), hf, hP)[0])
        y = F.interpolate(b, scale_factor=.25, mode='area').to(DEV); o = F.interpolate(restore(y, r / 4), size=b.shape[-2:], mode='bilinear')[0, 0].cpu().numpy(); ink = np.clip(np.median(o) - o, 0, None)
        try: rd = ' '.join(O.read(OC, ink).split())
        except Exception: rd = ''
        H.append(dict(level=L, acc=1 - cer(rd, tx) * 1.0 if tx else 0))
    log('HDC', L, np.mean([h['acc'] for h in H if h['level'] == L])); RES['hdc'] = H; json.dump(RES, open(OUT / 'v3eval.json', 'w'), indent=1)
log('DONE')
