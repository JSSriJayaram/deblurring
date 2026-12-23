# New CV experiment, levels 15-19: physics-based test-time methods on top of the trained U-Net.
#  base : U-Net output (reference)
#  ens  : geometric self-ensemble (identity, h-flip, v-flip, hv-flip), averaged
#  dc   : data-consistency refinement of the output image: min ||A x - y||^2 + mu ||x - x0||^2 (A = fitted kernel + distortion)
#  ttt  : test-time training (self-supervised reblur loss, cf. "Clean images are hard to reblur", DIP-style adaptation):
#         per image, fine-tune a copy of the U-Net on ||A f(u) - y||_1 + mu ||f(u) - f0(u)||_1, no ground truth used
# Settings (steps K, mu) are chosen per level on validation photos only; all settings are also logged on test.
import sys, glob, json, re, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/ocr_lib.py').parent; sys.path.insert(0, str(PK)); import hdc_restore as R; import ocr_lib as O
DEV = torch.device('cuda'); OUT = Path('/kaggle/working'); torch.manual_seed(0); T0 = time.time()
LEVELS = [15, 16, 17]; NVAL = 8; KS = [10, 25, 50]; MUS = [0.0, 0.5]
def log(*a): print(f'{time.time() - T0:7.0f}s', *a, flush=True)
def norm(s): return ' '.join(s.split())
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def lines_of(p): return [x.strip() for x in Path(p).with_suffix('.txt').read_text(errors='ignore').splitlines() if x.strip()]
def distort(blur, im):
    b_, _, h, w = im.shape; v = (w - h) // 2
    p_ = F.pad(im, (0, 0, v, v), mode='reflect')
    o = F.grid_sample(p_, blur.grid(False).expand(b_, -1, -1, -1), mode='bilinear', padding_mode='reflection', align_corners=False)
    return o[..., v:w - v, :]
OCR = O.load(PK / 'crnn_l15_19.pt', 'crnn', DEV)
def score(p, ps, s_true, truth):
    img = (p + ps).clamp(0, 1); o = img[0, 0].detach().cpu().numpy(); ink = np.clip(np.median(o) - o, 0, None)
    try: rd = norm(O.read(OCR, ink))
    except Exception: rd = ''
    acc = 1 - lev(rd, truth) / max(1, len(truth))
    mse = float(((p.clamp(-1, 0.2) - s_true) ** 2).mean()) if s_true is not None else None
    # PSNR on the full image as in our earlier tables
    ps_ = float(10 * np.log10(1 / max(float((((p + ps).clamp(0, 1) - (s_true + ps)) ** 2).mean()), 1e-12)))
    return dict(acc=acc, psnr=ps_, read=rd)
def run_image(blur, net, b, ps, pb, sharp, truth):
    y = (b - pb).to(DEV); ps = ps.to(DEV); s_true = (sharp.to(DEV) - ps)
    u = blur.undistort(y); A = lambda x: distort(blur, blur.conv2d(x)); res = {}
    with torch.no_grad():
        p0 = net(u).float(); res['base'] = score(p0, ps, s_true, truth)
        e = p0 + net(u.flip(-1)).flip(-1) + net(u.flip(-2)).flip(-2) + net(u.flip(-1, -2)).flip(-1, -2)
        res['ens'] = score(e / 4, ps, s_true, truth)
    for mu in [0.1, 1.0]:  # image-space data consistency
        x = p0.clone().requires_grad_(True); opt = torch.optim.Adam([x], lr=2e-3)
        for it in range(40):
            l = ((A(x) - y) ** 2).mean() + mu * ((x - p0) ** 2).mean() * 1e-2
            opt.zero_grad(); l.backward(); opt.step()
        res[f'dc_mu{mu}'] = score(x.detach(), ps, s_true, truth)
    for mu in MUS:  # weight-space test-time training
        m = copy.deepcopy(net).train(); opt = torch.optim.Adam(m.parameters(), lr=1e-5)
        for k in range(1, max(KS) + 1):
            p = m(u).float(); l = (A(p) - y).abs().mean() + mu * (p - p0).abs().mean()
            opt.zero_grad(); l.backward(); opt.step()
            if k in KS:
                with torch.no_grad(): res[f'ttt_K{k}_mu{mu}'] = score(m.eval()(u).float(), ps, s_true, truth); m.train()
        del m
    torch.cuda.empty_cache(); return res
def summ(rows): return {k: dict(acc=float(np.mean([r[k]['acc'] for r in rows])), psnr=float(np.mean([r[k]['psnr'] for r in rows]))) for k in rows[0]}
ALL = {}
for L in LEVELS:
    blur, net = R.load_bundle(PK / f'level_{L}', DEV)
    for p_ in net.parameters(): p_.requires_grad_(True)
    for p_ in blur.parameters(): p_.requires_grad_(False)
    sp = json.loads((PK / f'level_{L}' / 'split.json').read_text()); VA = set(sp['validation'])
    root = one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[1]
    ps, pb = R.load(one(str(root / 'Times' / 'CAM01' / '*_PSF.tif'))), R.load(one(str(root / 'Times' / 'CAM02' / '*_PSF.tif')))
    val = []
    for font in ['Times', 'Verdana']:
        for p in sorted((root / font / 'CAM01').glob('*sample_*.tif')):
            if p.name.startswith('._'): continue
            rid = f"{font.lower()}_{int(re.search(r'sample_(\d+)', p.name).group(1)):04d}"
            if rid in VA and sum(1 for v in val if v[0] == font) < NVAL // 2: val.append((font, p))
    vrows = []
    for font, p in val:
        vrows.append(run_image(blur, net, R.load(root / font / 'CAM02' / p.name), ps, pb, R.load(p), norm(' '.join(lines_of(p)))))
    vs = summ(vrows); log('L', L, 'VAL', json.dumps({k: (round(v['acc'], 4), round(v['psnr'], 2)) for k, v in vs.items()}))
    TPB = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); TB = TPB.parent; TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused'))
    tps, tpb = R.load(TS / TPB.name), R.load(TPB); trows = []
    for p in sorted(TB.glob(f'*Step_{L}_*sample_*.tif')):
        if p.name.startswith('._'): continue
        r = run_image(blur, net, R.load(p), tps, tpb, R.load(TS / p.name), norm(' '.join(lines_of(TS / p.name))))
        r_ = {k: v for k, v in r.items()}; trows.append(r_)
        if len(trows) % 10 == 0: log('L', L, 'test', len(trows))
    ts = summ(trows)
    pick = max(vs, key=lambda k: (vs[k]['acc'], vs[k]['psnr']))
    ALL[L] = dict(val=vs, test=ts, chosen_on_val=pick, chosen_test=ts[pick], base_test=ts['base'],
                  reads=[{k: r[k]['read'] for k in ['base', pick]} for r in trows[:6]])
    log('L', L, 'TEST', json.dumps({k: (round(v['acc'], 4), round(v['psnr'], 2)) for k, v in ts.items()}), 'PICK', pick)
    (OUT / 'cvx.json').write_text(json.dumps(ALL, indent=1))
    del blur, net; torch.cuda.empty_cache()
log('DONE')
