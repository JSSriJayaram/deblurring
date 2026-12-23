# Is the leftover 30% sensor noise (unfixable) or model error (fixable)? Look at the residual's frequency content.
import sys, glob, json, re
from pathlib import Path
import numpy as np, torch
B = Path(sorted(glob.glob('/kaggle/input/**/hdc_restore.py', recursive=True), key=len)[0]).parent; sys.path.insert(0, str(B)); import hdc_restore as R
def one(p): return Path(sorted([h for h in glob.glob(p, recursive=True) if '/._' not in h], key=len)[0])
BUN = one('/kaggle/input/**/level17/bundle/unet.pt').parent; split = json.loads((BUN / 'split.json').read_text())
ROOT = one('/kaggle/input/**/step17/Times/CAM01').parents[1]
SN = lambda n: int(re.search(r'sample_(\d+)', n).group(1))
rows = {'%s_%04d' % (f.lower(), SN(p.name)): (p, ROOT / f / 'CAM02' / p.name) for f in ['Times', 'Verdana'] for p in (ROOT / f / 'CAM01').glob('*sample_*.tif') if not p.name.startswith('._')}
PS = R.load(one(str(ROOT / 'Times/CAM01/*_PSF.tif'))); PB = R.load(one(str(ROOT / 'Times/CAM02/*_PSF.tif')))
blur, _ = R.load_bundle(BUN, torch.device('cpu')); M = 64
out = []
for rid in (split['validation'] + split['internal_test'])[:12]:
    s, b = (R.load(x) for x in rows[rid]); s = s - PS; b = b - PB
    with torch.no_grad(): p = blur.conv2d(s); yb = blur.undistort(b)
    p = p[0, 0, M:-M, M:-M].numpy(); y = yb[0, 0, M:-M, M:-M].numpy(); yraw = b[0, 0, M:-M, M:-M].numpy()
    pc, yc = p - p.mean(), y - y.mean(); p = (pc * yc).sum() / (pc * pc).sum() * pc; r = yc - p
    # noise: the true blurred image is very smooth, so pixel-to-pixel differences are almost pure noise
    d = (yraw[1:-1, 1:-1] * 4 - yraw[:-2, 1:-1] - yraw[2:, 1:-1] - yraw[1:-1, :-2] - yraw[1:-1, 2:]); sig2 = (1.4826 * np.median(np.abs(d - np.median(d)))) ** 2 / 20
    F_ = np.abs(np.fft.rfft2(r)) ** 2; fy = np.fft.fftfreq(r.shape[0])[:, None]; fx = np.fft.rfftfreq(r.shape[1])[None]; fr = np.sqrt(fy ** 2 + fx ** 2)
    bands = {f'<{c}': float(F_[fr < c].sum() / F_.sum()) for c in (0.002, 0.005, 0.01, 0.03, 0.1)}
    q8 = 2 ** -8 / 1; quant = (1 / 255) ** 2 / 12
    out.append(dict(id=rid, rel_resid=float((r ** 2).mean() / (yc ** 2).var() if False else (r ** 2).sum() / (yc ** 2).sum()), noise_share=float(sig2 / yc.var()),
                    quant_share=float(quant / yc.var()), resid_energy_below_freq=bands, signal_std=float(yc.std())))
    print(out[-1], flush=True)
import pandas as pd; df = pd.DataFrame(out)
print('MEDIAN rel_resid', df.rel_resid.median(), 'noise_share', df.noise_share.median(), 'quant_share', df.quant_share.median())
print('MEDIAN resid fraction below freq', pd.DataFrame(list(df.resid_energy_below_freq)).median().to_dict())
