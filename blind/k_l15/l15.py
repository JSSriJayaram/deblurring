import sys, glob, json, re, time, random, math, os
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
T0 = time.time(); OUT = Path('/kaggle/working'); (OUT / 'figs').mkdir(exist_ok=True); DEV = torch.device('cpu')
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
# blind PSF radius of TRAINING vs TEST photos, levels 12-15
t = sorted(p for p in one('/kaggle/input/**/step12/Times/CAM01').glob('*sample_*.tif') if not p.name.startswith('._'))[:12]
pf, pP = B.sharp_prior([R.load(p)[0, 0].numpy().astype(np.float64) for p in t]); res = {}
f = lambda ps: [float(B.estimate_radius(R.load(p)[0, 0].numpy().astype(np.float64), pf, pP)[0]) for p in ps]
for L in range(12, 16):
    tr = [p for p in one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[0].glob('CAM02/*sample_*.tif') if not p.name.startswith('._')]
    res[L] = dict(train=f(sorted(tr)[:15]), test=f(test_set(L)[2][:15])); log(L, 'train', np.median(res[L]['train']), 'test', np.median(res[L]['test']))
json.dump(res, open(OUT / 'l15.json', 'w'))
