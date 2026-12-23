# Level 15: why validation (training-session photos) reads 90% but the official test reads 63%.
import glob, json, re
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = Path('/kaggle/working'); R = {}
def one(p):
    h = sorted([x for x in glob.glob(p, recursive=True) if '/._' not in x], key=len); assert h, p; return Path(h[0])
def load(p): return np.asarray(Image.open(p), dtype=np.float64) / 65535.0 if Image.open(p).mode.startswith('I') else np.asarray(Image.open(p).convert('L'), dtype=np.float64) / 255.0
L = 15
TPB = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); TB = TPB.parent; TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused'))
ROOT = one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[1]
psf = {'test_sharp': load(TS / TPB.name), 'test_blur': load(TPB),
       'train_sharp': load(one(str(ROOT / 'Times' / 'CAM01' / '*_PSF.tif'))), 'train_blur': load(one(str(ROOT / 'Times' / 'CAM02' / '*_PSF.tif')))}
try: psf['trainV_blur'] = load(one(str(ROOT / 'Verdana' / 'CAM02' / '*_PSF.tif')))
except Exception: pass
for k, v in psf.items(): R['psf_' + k] = dict(shape=v.shape, mean=v.mean(), p1=np.percentile(v, 1), p99=np.percentile(v, 99), min=v.min(), max=v.max())
def dot(img):  # point source = darkest/brightest blob relative to median
    d = img - np.median(img); s = d if abs(d.max()) > abs(d.min()) else -d
    s = np.clip(s - np.percentile(s, 99), 0, None); m = s.sum()
    yy, xx = np.indices(s.shape); cy, cx = (s * yy).sum() / m, (s * xx).sum() / m
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2); rr = np.sqrt((s * r ** 2).sum() / m)
    return dict(cy=cy, cx=cx, rms_radius=rr, mass=m), s
fig, ax = plt.subplots(2, len(psf), figsize=(5 * len(psf), 8))
for i, (k, v) in enumerate(psf.items()):
    info, s = dot(v); R['dot_' + k] = info
    ax[0, i].imshow(v, cmap='gray'); ax[0, i].set_title(k)
    cy, cx = int(info['cy']), int(info['cx']); c = v[max(cy - 250, 0):cy + 250, max(cx - 250, 0):cx + 250]
    ax[1, i].imshow(c, cmap='gray'); ax[1, i].set_title(f"rms r={info['rms_radius']:.1f}")
plt.tight_layout(); plt.savefig(OUT / 'psf_compare.png', dpi=90); plt.close()
# blur transfer: radial |B|/|S| on sample pairs (background removed by each set's own PSF photo)
def mtf(sharp, blur, bs, bb):
    s = bs - sharp; b = bb - blur; s -= s.mean(); b -= b.mean()
    w = np.outer(np.hanning(s.shape[0]), np.hanning(s.shape[1]))
    S = np.abs(np.fft.fftshift(np.fft.fft2(s * w))); B = np.abs(np.fft.fftshift(np.fft.fft2(b * w)))
    yy, xx = np.indices(S.shape); r = np.hypot((yy - S.shape[0] / 2) / S.shape[0], (xx - S.shape[1] / 2) / S.shape[1])
    bins = np.linspace(0, 0.1, 41); idx = np.digitize(r, bins)
    return np.array([B[idx == i].mean() / (S[idx == i].mean() + 1e-9) for i in range(1, 41)]), bins
curves = {}; geo = {}
def rows_profile(sharp, bs):
    ink = np.clip(bs - sharp, 0, None); p = ink.mean(1); t = p > p.max() * 0.3; rr = np.where(t)[0]
    return dict(top=int(rr.min()), bottom=int(rr.max()), ink_total=float(ink.sum()))
test = sorted([p for p in TB.glob(f'*Step_{L}_*sample_*.tif') if not p.name.startswith('._')])
for p in test[::4]:
    s, b = load(TS / p.name), load(p); c, bins = mtf(s, b, psf['test_sharp'], psf['test_blur'])
    curves.setdefault('test', []).append(c); geo.setdefault('test', []).append(rows_profile(s, psf['test_sharp']))
for font in ['Times', 'Verdana']:
    ps = sorted([p for p in (ROOT / font / 'CAM01').glob('*sample_*.tif') if not p.name.startswith('._')])[:6]
    bsp = load(one(str(ROOT / font / 'CAM01' / '*_PSF.tif'))); bbp = load(one(str(ROOT / font / 'CAM02' / '*_PSF.tif')))
    for p in ps:
        s, b = load(p), load(ROOT / font / 'CAM02' / p.name); c, bins = mtf(s, b, bsp, bbp)
        curves.setdefault('train', []).append(c); geo.setdefault('train', []).append(rows_profile(s, bsp))
R['test_files_example'] = [p.name for p in test[:3]]; R['geometry'] = geo
plt.figure(figsize=(7, 4))
for k, v in curves.items():
    m = np.mean(v, 0); R['mtf_' + k] = m.tolist(); plt.plot(bins[1:], m, label=f'{k} (n={len(v)})')
plt.yscale('log'); plt.xlabel('spatial frequency (cycles/pixel)'); plt.ylabel('|blurred| / |sharp|'); plt.legend(); plt.title('Level 15 blur transfer: train vs official test')
plt.savefig(OUT / 'mtf_compare.png', dpi=110); plt.close()
(OUT / 'gap15.json').write_text(json.dumps(R, indent=1, default=float)); print(json.dumps(R, indent=1, default=float)[:6000])
