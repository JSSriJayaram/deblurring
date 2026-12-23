import sys, glob, json, re, time, random, math, os
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
T0 = time.time(); OUT = Path('/kaggle/working'); (OUT / 'figs').mkdir(exist_ok=True); DEV = torch.device('cuda')
random.seed(0); np.random.seed(0); torch.manual_seed(0)
def log(*a): print(f'{time.time() - T0:7.0f}s', *a, flush=True)
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/scale.py').parent; sys.path.insert(0, str(PK))
import hdc_restore as R, ocr_lib as O, blindpsf as B, background as BG
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def truth_of(p): return ' '.join(Path(p).with_suffix('.txt').read_text(errors='ignore').split())
OCR = O.load(PK / 'crnn_robust.pt', 'crnn', DEV)
def ocr(img, truth):
    o = img[0, 0].float().cpu().numpy(); ink = np.clip(np.median(o) - o, 0, None)
    try: rd = ' '.join(O.read(OCR, ink).split())
    except Exception: rd = ''
    return 1 - lev(rd, truth) / max(1, len(truth)), rd
def psnr(a, b): return float(10 * np.log10(1 / max(float(((a.cpu() - b.cpu()) ** 2).mean()), 1e-12)))
def test_set(L):
    pbp = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); tb = pbp.parent; ts = Path(str(tb).replace('CAM02_blurred', 'CAM01_focused'))
    return pbp, ts / pbp.name, sorted(p for p in tb.glob(f'*Step_{L}_*sample_*.tif') if not p.name.startswith('._')), ts
# (1) dump reduced PSF / LSF calibration photos of both cameras; (2) general document model (never trained on HDC) on HDC 0-15
P = one('/kaggle/input/**/universal_defs.py').parent; sys.path.insert(0, str(P)); import universal_defs as U
net = U.UNet(); net.load_state_dict(torch.load(P / 'universal_v2.pt', map_location='cpu')); net = net.to(DEV).eval(); D = {}
for L in range(20):
    pbp, psp, ims, ts = test_set(L)
    for cam, d in (('blur', pbp.parent), ('sharp', psp.parent)):
        for kind in ('PSF', 'LSF_X', 'LSF_Y'):
            f = d / pbp.name.replace('PSF', kind)
            if f.exists():
                from PIL import Image
                a = np.asarray(Image.open(f)).astype(np.float32); a = a / (65535 if a.max() > 255 else 255)
                D[f'{cam}_{kind}_{L}'] = F.avg_pool2d(torch.from_numpy(a)[None, None], 4)[0, 0].numpy().astype(np.float16)
np.savez_compressed(OUT / 'calib.npz', **D); log('calibration photos', len(D))
tr = sorted(p for p in glob.glob('/kaggle/input/**/step0/*/CAM01/*sample_*.tif', recursive=True) if '/._' not in p); random.shuffle(tr)
pf, pP = B.sharp_prior([R.load(p)[0, 0].numpy().astype(np.float64) for p in tr[:12]]); rows = []
for L in range(16):
    _, _, ims, ts = test_set(L)
    for p in ims:
        b = R.load(p); gt = R.load(ts / p.name); tx = truth_of(ts / p.name); r = float(B.estimate_radius(b[0, 0].numpy().astype(np.float64), pf, pP)[0]); row = dict(level=L, id=p.name, r=r)
        for f in (1, 4, 5, 6):
            y = F.interpolate(b, scale_factor=1 / f, mode='area') if f > 1 else b
            with torch.no_grad(): inp, med = U.net_input(y.to(DEV), r / f); o = (net(inp) + med).clamp(0, 1)
            o = F.interpolate(o, size=b.shape[-2:], mode='bilinear'); row[f'acc{f}'], row[f'read{f}'] = ocr(o, tx); row[f'psnr{f}'] = psnr(o, gt)
        rows.append(row)
    g = [r for r in rows if r['level'] == L]; log('L', L, {k: round(float(np.mean([x[k] for x in g])), 3) for k in g[0] if k[:3] in ('acc', 'psn')})
    json.dump(rows, open(OUT / 'univ_hdc.json', 'w'))
log('DONE')
