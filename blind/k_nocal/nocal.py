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
# Fine-tune the level 10-15 U-Nets to work WITHOUT a calibration photo: input = photo - background estimated from the photo.
# Training photos only (own level + some from neighbouring levels); best epoch by OCR on validation photos; official test used once.
import copy
from multiprocessing import get_context
LV = range(10, 16); TABLE = {int(k): v for k, v in json.load(open(one('/kaggle/input/**/blind2.json')))['table'].items()}
def bdir(L):
    p = PK / f'level_{L}'; return p if (p / 'unet.pt').exists() else one(f'/kaggle/input/**/hdc2021-level{L}-unet-deblurring/**/unet.pt').parent
_s0 = one('/kaggle/input/**/step10/Times/CAM01').glob('*sample_*.tif')
pf, pP = B.sharp_prior([R.load(p)[0, 0].numpy().astype(np.float64) for p in sorted(x for x in _s0 if not x.name.startswith('._'))[:12]])
def level_of(r): return min(TABLE, key=lambda L: abs(np.log(r) - np.log(TABLE[L])))
def prep(path):  # blind radius and background-free photo, from the photo alone
    a = R.load(path)[0, 0].numpy(); r = float(B.estimate_radius(a.astype(np.float64), pf, pP)[0]); bg, _ = BG.estimate_background(a, r)
    return r, (a - bg).astype(np.float16), float(np.median(bg))
if __name__ == '__main__':
    items = []; tests = []
    for L in LV:
        sp = json.loads((bdir(L) / 'split.json').read_text()); root = one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[1]
        ps = R.load(one(str(root / 'Times' / 'CAM01' / '*_PSF.tif')))[0, 0].numpy()
        for font in ('Times', 'Verdana'):
            for p in sorted((root / font / 'CAM01').glob('*sample_*.tif')):
                if p.name.startswith('._'): continue
                rid = f"{font.lower()}_{int(re.search(r'sample_(\d+)', p.name).group(1)):04d}"
                st = 'train' if rid in sp['train'] else 'val' if rid in sp['validation'] else None
                if st: items.append(dict(L=L, st=st, b=root / font / 'CAM02' / p.name, s=p, ps=ps, tx=truth_of(p)))
        _, _, ims, ts = test_set(L); tests += [dict(L=L, b=p, s=ts / p.name, tx=truth_of(ts / p.name)) for p in ims]
    log('photos', len(items), 'test', len(tests))
    allp = [str(i['b']) for i in items + tests]
    with get_context('fork').Pool(4) as pool: pre = pool.map(prep, allp, chunksize=4)
    for i, (r, y, m) in zip(items + tests, pre): i.update(r=r, y=torch.from_numpy(y), m=m)
    for i in items: i['t'] = torch.from_numpy((R.load(i['s'])[0, 0].numpy() - i['ps']).astype(np.float16))
    log('prepared'); NETS = {}; H = {}
    def run(blur, net, i):
        with torch.no_grad(): u = blur.undistort(i['y'][None, None].float().to(DEV))
        return net(u).float()
    def acc(blur, net, its):
        net.eval()
        with torch.no_grad(): return float(np.mean([ocr((run(blur, net, i) + .9).clamp(0, 1), i['tx'])[0] for i in its]))
    for L in LV:
        blur, net = R.load_bundle(bdir(L), DEV); [p.requires_grad_(False) for p in blur.parameters()]; [p.requires_grad_(True) for p in net.parameters()]
        own = [i for i in items if i['L'] == L and i['st'] == 'train']; nb = [i for i in items if abs(i['L'] - L) == 1 and i['st'] == 'train']; va = [i for i in items if i['L'] == L and i['st'] == 'val']
        EP = 14; opt = torch.optim.AdamW(net.parameters(), 1e-4); n = len(own) + 60; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * n)
        best = (acc(blur, net, va), -1); st = copy.deepcopy(net.state_dict()); H[L] = [best]
        for ep in range(EP):
            net.train(); pool_ = own + random.sample(nb, min(60, len(nb))); random.shuffle(pool_)
            for i in pool_:
                with torch.no_grad(): u = blur.undistort(i['y'][None, None].float().to(DEV))
                with torch.autocast('cuda', dtype=torch.float16): p = net(u)
                d = p.float() - i['t'][None, None].float().to(DEV); l = d.abs().mean() + .1 * (d ** 2).mean()
                opt.zero_grad(); (l * 128).backward()
                for q in net.parameters(): q.grad /= 128
                if torch.isfinite(nn.utils.clip_grad_norm_(net.parameters(), 1.)): opt.step()
                sch.step()
            a = acc(blur, net, va); H[L].append((a, ep)); log('L', L, 'ep', ep, 'val acc', round(a, 4))
            if a > best[0]: best = (a, ep); st = copy.deepcopy(net.state_dict())
        net.load_state_dict(st); net.eval(); NETS[L] = (blur, net); torch.save(st, OUT / f'nocal_L{L}.pt'); log('L', L, 'best', best)
    rows = []; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for i in tests:  # level unknown: use the blind one
        Lh = level_of(i['r']); blur, net = NETS[min(15, max(10, Lh))]
        with torch.no_grad(): o = (run(blur, net, i) + i['m']).clamp(0, 1)
        gt = R.load(i['s']); a, rd = ocr(o, i['tx']); rows.append(dict(level=i['L'], id=i['b'].name, r=i['r'], L_hat=Lh, acc=a, psnr=psnr(o, gt), read=rd, truth=i['tx'], font='Times' if 'timesR' in i['b'].name else 'Verdana'))
        if sum(x['level'] == i['L'] for x in rows) in (3, 25):
            fig, ax = plt.subplots(1, 3, figsize=(21, 4.8))
            for x, im, t in zip(ax, (R.load(i['b']), o.cpu(), gt), (f"input photo (true level {i['L']}; blind estimate {Lh})", 'deblurred, no calibration | OCR: ' + rd, 'sharp photo | ' + i['tx'])): x.imshow(im[0, 0], cmap='gray'); x.set_title(t); x.axis('off')
            plt.tight_layout(); plt.savefig(OUT / 'figs' / f"nocal_L{i['L']}_{rows[-1]['font']}.png", dpi=75); plt.close()
    json.dump(dict(rows=rows, hist=H), open(OUT / 'nocal.json', 'w'), indent=1)
    for L in LV: g = [x for x in rows if x['level'] == L]; log('TEST', L, np.mean([x['acc'] for x in g]), np.mean([x['psnr'] for x in g]))
    log('DONE')
