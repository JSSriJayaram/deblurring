# Level 9 intermediate outputs for the three input-size variants: native 1460x2360, power-of-2 1024x2048, padding to 1472x2368.
import sys, glob, json, re
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/ocr_lib.py').parent; sys.path.insert(0, str(PK)); import hdc_restore as R; import ocr_lib as O
DEV = torch.device('cuda'); OUT = Path('/kaggle/working/figs'); OUT.mkdir(parents=True, exist_ok=True)
OCR = O.load(PK / 'crnn_robust.pt', 'crnn', DEV)
def mdir(slug): return one(f'/kaggle/input/**/{slug}/**/unet.pt').parent
V = {'Native 1460x2360': mdir('hdc2021-level9-unet-deblurring'), 'Power of 2 1024x2048': mdir('hdc2021-level9-unet-pow2'), 'Padding 1472x2368': mdir('hdc2021-level9-unet-pad32')}
print(V)
TROOT = one('/kaggle/input/**/CAM02_blurred/step9').parents[1]
TB, TS = TROOT / 'CAM02_blurred' / 'step9', TROOT / 'CAM01_focused' / 'step9'
ps, pb = R.load(one(str(TS / '*PSF*.tif'))).to(DEV), R.load(one(str(TB / '*PSF*.tif'))).to(DEV)
def lines_of(p): return [x.strip() for x in Path(p).with_suffix('.txt').read_text(errors='ignore').splitlines() if x.strip()]
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
acts = {}
def hook(n): return lambda m, i, o: acts.__setitem__(n, o.detach())
def run(kind, blur, net, b):
    u = blur.undistort(b - pb); h, w = u.shape[-2:]
    if kind.startswith('Power'): x = F.interpolate(u, size=(1024, 2048), mode='area'); y = net(x); p = F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False)
    elif kind.startswith('Padding'): x = F.pad(u, (0, 2368 - w, 0, 1472 - h)); y = net(x); p = y[..., :h, :w]
    else: x = u; y = net(x); p = y
    return u, x, y, p.float(), (p.float() + ps).clamp(0, 1)
def npy(t): return t[0, 0].float().cpu().numpy()
def read(img):
    o = npy(img); ink = np.clip(np.median(o) - o, 0, None)
    try: return ' '.join(O.read(OCR, ink).split())
    except Exception: return ''
nets = {k: R.load_bundle(d, DEV) for k, d in V.items()}
for k, (blur, net) in nets.items():
    for n in ['e1', 'e2', 'e4', 'br', 'd1']: getattr(net, n).register_forward_hook(hook(k + n))
summary = {k: dict(psnr=[], acc=[]) for k in V}
samples = sorted(p for p in TB.glob('*sample_*.tif') if not p.name.startswith('._'))
show = [p for p in samples if 'timesR' in p.name][:1] + [p for p in samples if 'verdana' in p.name.lower()][:1]
with torch.no_grad():
    for p in samples:
        b = R.load(p).to(DEV); gt = (R.load(TS / p.name).to(DEV)); truth = ' '.join(' '.join(lines_of(TS / p.name)).split())
        res = {}
        for k, (blur, net) in nets.items():
            res[k] = run(k, blur, net, b); img = res[k][4]
            summary[k]['psnr'].append(float(10 * np.log10(1 / float(((img - gt) ** 2).mean()))))
            summary[k]['acc'].append(1 - lev(read(img), truth) / max(1, len(truth)))
        if p not in show: continue
        tag = 'times' if 'timesR' in p.name else 'verdana'
        # figure 1: pipeline rows = variants
        fig, ax = plt.subplots(3, 6, figsize=(30, 11))
        for r, k in enumerate(V):
            u, x, y, pr, img = res[k]; ps_ = 10 * np.log10(1 / float(((img - gt) ** 2).mean()))
            panels = [(npy(b), '1. blurred photo'), (npy(u), '2. minus calibration, undistorted'),
                      (npy(x), f'3. network input {tuple(x.shape[-2:])}'), (npy(y), f'4. network output {tuple(y.shape[-2:])}'),
                      (npy(img), '5. final image 1460x2360'), (np.abs(npy(img) - npy(gt)), f'6. |error|  PSNR {ps_:.2f} dB')]
            for c, (im, t) in enumerate(panels):
                ax[r, c].imshow(im, cmap='magma' if c == 5 else 'gray', vmin=0 if c == 5 else None, vmax=0.5 if c == 5 else None); ax[r, c].set_title(t, fontsize=12); ax[r, c].axis('off')
            ax[r, 0].text(-0.08, 0.5, k, transform=ax[r, 0].transAxes, rotation=90, va='center', ha='right', fontsize=15, weight='bold')
        plt.tight_layout(); plt.savefig(OUT / f'L9_{tag}_1_pipeline.png', dpi=110); plt.close()
        # figure 2: zoom on strokes + OCR reading
        fig, ax = plt.subplots(1, 4, figsize=(26, 5.5)); y0, x0 = 560, 700; sl = (slice(y0, y0 + 260), slice(x0, x0 + 900))
        ax[0].imshow(npy(gt)[sl], cmap='gray', vmin=0, vmax=1); ax[0].set_title('ground truth (zoom)\n' + truth[:40], fontsize=12)
        for c, k in enumerate(V, 1):
            img = res[k][4]; ax[c].imshow(npy(img)[sl], cmap='gray', vmin=0, vmax=1)
            ax[c].set_title(f'{k} (zoom)\nOCR: {read(img)[:40]}', fontsize=12)
        for a in ax: a.axis('off')
        plt.tight_layout(); plt.savefig(OUT / f'L9_{tag}_2_zoom_ocr.png', dpi=110); plt.close()
        # figure 3: activations, rows = variants, cols = stages (strongest channel)
        fig, ax = plt.subplots(3, 5, figsize=(28, 10))
        for r, k in enumerate(V):
            run(k, *nets[k], b)
            for c, n in enumerate(['e1', 'e2', 'e4', 'br', 'd1']):
                a = acts[k + n][0]; ch = int(a.abs().mean((1, 2)).argmax())
                ax[r, c].imshow(a[ch].float().cpu().numpy(), cmap='viridis'); ax[r, c].set_title(f'{n} ch{ch} {tuple(a.shape[-2:])}', fontsize=12); ax[r, c].axis('off')
            ax[r, 0].text(-0.08, 0.5, k, transform=ax[r, 0].transAxes, rotation=90, va='center', ha='right', fontsize=14, weight='bold')
        plt.tight_layout(); plt.savefig(OUT / f'L9_{tag}_3_activations.png', dpi=100); plt.close()
S = {k: dict(psnr=float(np.mean(v['psnr'])), crnn_acc=float(np.mean(v['acc']))) for k, v in summary.items()}
(OUT / 'summary.json').write_text(json.dumps(S, indent=1)); print(S)
