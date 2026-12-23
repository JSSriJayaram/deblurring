# Level 15 test-time input calibration: test blurred photos carry ~20% more contrast than training photos.
# Rescale (blurred - PSF_blurred) by alpha before the U-Net. alpha_est is computed from blurred photos only (no test labels).
import sys, glob, json, re, math
from pathlib import Path
import numpy as np, torch
L = 15
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
P = one('/kaggle/input/**/ocr_lib.py').parent; sys.path.insert(0, str(P)); import hdc_restore as R; import ocr_lib as O
DEV = torch.device('cuda'); OUT = Path('/kaggle/working')
DB = one(f'/kaggle/input/**/level_{L}/denoiser_ema.pt').parent; blur, net = R.load_bundle(DB, DEV); net.eval()
crnn = O.load(P / 'crnn_robust.pt', 'crnn', DEV)
TPB = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); TB = TPB.parent; TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused'))
CAL = {'test': (R.load(TS / TPB.name).to(DEV), R.load(TPB).to(DEV))}
ROOT = one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[1]
CAL['val'] = (R.load(one(str(ROOT / 'Times' / 'CAM01' / '*_PSF.tif'))).to(DEV), R.load(one(str(ROOT / 'Times' / 'CAM02' / '*_PSF.tif'))).to(DEV))
VAL = set(json.loads((P / 'split.json').read_text())['validation']); TRN = set(json.loads((P / 'split.json').read_text())['train'])
rows = []
for font, tag in [('Times', 'timesR'), ('Verdana', 'verdanaRef')]:
    for p in sorted(TB.glob(f'*Step_{L}_*{tag}*sample_*.tif')):
        if not p.name.startswith('._'): rows.append(dict(set='test', font=font, blurred=p, sharp=TS / p.name))
train_rows = []
for font in ['Times', 'Verdana']:
    for p in sorted((ROOT / font / 'CAM01').glob('*sample_*.tif')):
        if p.name.startswith('._'): continue
        rid = f"{font.lower()}_{int(re.search(r'sample_(\d+)', p.name).group(1)):04d}"
        d = dict(set='val', font=font, sharp=p, blurred=ROOT / font / 'CAM02' / p.name)
        if rid in VAL: rows.append(d)
        elif rid in TRN: train_rows.append(d)
def norm(s): return ' '.join(s.split())
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
# label-free calibration statistic: robust spread of the background-removed blurred photo
def spread(r):
    b = R.load(r['blurred']).to(DEV); d = (b - CAL[r['set']][1])[0, 0]
    q = torch.quantile(d.flatten()[::7].float(), torch.tensor([0.02, 0.98], device=DEV)); return float(q[1] - q[0])
s_train = np.median([spread(r) for r in train_rows[::6]]); s_test = np.median([spread(r) for r in rows if r['set'] == 'test'])
s_val = np.median([spread(r) for r in rows if r['set'] == 'val'])
alpha_est = s_train / s_test; print('spread train', s_train, 'val', s_val, 'test', s_test, 'alpha_est', alpha_est, flush=True)
ALPHAS = sorted(set([0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, round(alpha_est, 3)]))
res = {a: {'val': [], 'test': []} for a in ALPHAS}
for r in rows:
    PS, PB = CAL[r['set']]; b = R.load(r['blurred']).to(DEV); s = R.load(r['sharp']).to(DEV)
    truth = norm(' '.join(x.strip() for x in r['sharp'].with_suffix('.txt').read_text(errors='ignore').splitlines() if x.strip()))
    for a in ALPHAS:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            p = net(blur.undistort(a * (b - PB))).float() / a
        mse = float(((p - (s - PS)) ** 2).mean()); img = (p + PS).clamp(0, 1)[0, 0].cpu().numpy()
        ink = np.clip(np.median(img) - img, 0, None); txt = norm(O.read(crnn, ink))
        res[a][r['set']].append(dict(font=r['font'], psnr=10 * math.log10(1 / max(mse, 1e-12)), acc=1 - lev(txt, truth) / max(1, len(truth))))
    print(r['set'], r['font'], r['blurred'].name, {a: round(res[a][r['set']][-1]['acc'], 3) for a in ALPHAS}, flush=True)
summ = {'alpha_est': alpha_est, 'spread': dict(train=s_train, val=s_val, test=s_test), 'curve': {}}
for a in ALPHAS:
    c = {}
    for st in ['val', 'test']:
        v = res[a][st]; c[st] = dict(psnr=np.mean([x['psnr'] for x in v]), acc=np.mean([x['acc'] for x in v]),
                                     **{f'acc_{f}': np.mean([x['acc'] for x in v if x['font'] == f]) for f in ['Times', 'Verdana']})
    summ['curve'][str(a)] = c; print(a, c, flush=True)
(OUT / 'scale15.json').write_text(json.dumps(summ, indent=1, default=float))
