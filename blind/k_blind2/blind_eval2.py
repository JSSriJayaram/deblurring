# Blind deblurring v2, levels 0-15 with the level UNKNOWN.
#  Level = nearest level in a radius table built only from sharp TRAINING photos blurred by each level's fitted forward model.
#  Three settings for the paper background:  cal = that photo set's calibration photo (HDC standard),
#     camera = one flat-field photo of the camera (a TRAINING calibration photo, gain-matched; level unknown),
#     none = no calibration at all (radial vignetting model fitted on the photo, background.py).
#  Task 3: blind radius vs HDC's measured PSF photo (dark dot) for levels 0-19, with figures.
#  Task 4: zoom 0.5-1.5: scale from line pitch (lines visible) or from a layout fit (lines merged), then deblur.
import sys, glob, json, re, time, random
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/blindpsf.py').parent; sys.path.insert(0, str(PK))
import hdc_restore as R, ocr_lib as O, blindpsf as B, background as BG, scale as SC
DEV = torch.device('cuda'); OUT = Path('/kaggle/working'); (OUT / 'figs').mkdir(exist_ok=True); T0 = time.time()
random.seed(0); np.random.seed(0); torch.manual_seed(0)
def log(*a): print(f'{time.time() - T0:7.0f}s', *a, flush=True)
H, W = 1460, 2360
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def norm(s): return ' '.join(s.split())
def lines_of(p): return [x.strip() for x in Path(p).with_suffix('.txt').read_text(errors='ignore').splitlines() if x.strip()]
OCR = O.load(PK / 'crnn_robust.pt', 'crnn', DEV)
def ocr(img, truth):
    o = img[0, 0].float().cpu().numpy(); ink = np.clip(np.median(o) - o, 0, None)
    try: rd = norm(O.read(OCR, ink))
    except Exception: rd = ''
    return 1 - lev(rd, truth) / max(1, len(truth)), rd
def psnr(a, b): return float(10 * np.log10(1 / max(float(((a.cpu() - b.cpu()) ** 2).mean()), 1e-12)))
def bundle_dir(L):
    p = PK / f'level_{L}'
    return p if (p / 'unet.pt').exists() else one(f'/kaggle/input/**/hdc2021-level{L}-unet-deblurring/**/unet.pt').parent
def has_model(L):
    try: bundle_dir(L); return True
    except AssertionError: return False
LEVELS = [L for L in range(16) if has_model(L)]; MODELS = {}; log('levels with a model', LEVELS)
def model(L):
    if L not in MODELS: MODELS[L] = R.load_bundle(bundle_dir(L), DEV)
    return MODELS[L]
def distort(blur, im):
    b_, _, h, w = im.shape; v = (w - h) // 2; p_ = F.pad(im, (0, 0, v, v), mode='reflect')
    o = F.grid_sample(p_, blur.grid(False).expand(b_, -1, -1, -1), mode='bilinear', padding_mode='reflection', align_corners=False)
    return o[..., v:w - v, :]
def test_set(L):
    pbp = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); tb = pbp.parent; ts = Path(str(tb).replace('CAM02_blurred', 'CAM01_focused'))
    return pbp, ts / pbp.name, sorted(p for p in tb.glob(f'*Step_{L}_*sample_*.tif') if not p.name.startswith('._')), ts
# ---------------- training material (step 0 training photos only) ----------------
tr = sorted(p for p in glob.glob('/kaggle/input/**/step0/*/CAM01/*sample_*.tif', recursive=True) if '/._' not in p); random.shuffle(tr); tr = tr[:24]
SH = [R.load(p)[0, 0].numpy().astype(np.float64) for p in tr]
pf, pP = B.sharp_prior(SH[:12]); TEMPLATE = SC.make_template(SH[:12]); P0 = float(np.nanmedian([SC.line_pitch(s) for s in SH[:12]]))
FLAT = R.load(one('/kaggle/input/**/step0/Times/CAM02/*_PSF.tif'))  # one flat-field photo of the blurred camera (training set)
log('reference line pitch', P0)
table = {}
with torch.no_grad():
    for L in LEVELS:
        blur, _ = model(L); k = blur.conv2d.weight.clone(); blur.conv2d.weight.data = k / k.sum(); rs = []
        for s in SH[12:20]:
            x = torch.from_numpy(s).float()[None, None].to(DEV); b = distort(blur, blur.conv2d(x)); b = b + torch.randn_like(b) * 0.01
            rs.append(B.estimate_radius(b[0, 0].cpu().numpy(), pf, pP)[0])
        blur.conv2d.weight.data = k; table[L] = float(np.median(rs)); log('table', L, table[L])
def level_of(r): return min(LEVELS, key=lambda L: abs(np.log(r) - np.log(table[L])))
def background(b, mode, bg_cal, r):
    if mode == 'cal': return bg_cal
    a = b[0, 0].numpy()
    if mode == 'camera':
        f = FLAT[0, 0].numpy(); g = np.percentile(a, 90) / np.percentile(f, 90); return FLAT * float(g)
    bg, _ = BG.estimate_background(a, r); return torch.from_numpy(bg)[None, None]
@torch.no_grad()
def deblur(L, y):
    blur, net = model(L); return net(blur.undistort(y.to(DEV))).float()
# ---------------- tasks 1 + 3 ----------------
rows, psf_rows, figs = [], [], []
for L in range(20):
    pbp, psp, ims, ts = test_set(L)
    pbi = R.load(pbp)[0, 0].numpy().astype(np.float64)
    rs = [B.estimate_radius(R.load(p)[0, 0].numpy().astype(np.float64), pf, pP)[0] for p in ims[:10]]
    # measured PSF photo: a small DARK dot on paper, blurred by the lens -> a dark disk; radius from its area at half depth
    dsm = ndimage.gaussian_filter(np.median(pbi) - pbi, 3); cy, cx = np.unravel_index(np.argmax(dsm), dsm.shape)
    win = dsm[max(0, cy - 400):cy + 400, max(0, cx - 400):cx + 400]; dep = win.max()
    r_meas = float(np.sqrt((win > 0.5 * dep).sum() / np.pi))
    psf_rows.append(dict(level=L, r_blind_median=float(np.median(rs)), r_blind=[float(v) for v in rs], r_measured_psf_photo=r_meas, depth=float(dep), level_from_radius=level_of(float(np.median(rs))) if L < 16 else None))
    log('PSF', L, round(float(np.median(rs)), 1), 'measured', round(r_meas, 1), 'depth', round(float(dep), 3))
    if L in (0, 5, 9, 12, 15, 19):
        fig, ax = plt.subplots(1, 2, figsize=(10, 5)); c = win
        ax[0].imshow(c, cmap='magma'); ax[0].set_title(f'level {L}: measured PSF photo (dot, inverted)')
        yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]; rb = float(np.median(rs)); ax[1].imshow(c, cmap='gray')
        ax[1].add_patch(plt.Circle((c.shape[1] / 2, c.shape[0] / 2), rb, fill=False, color='lime', lw=2)); ax[1].add_patch(plt.Circle((c.shape[1] / 2, c.shape[0] / 2), r_meas, fill=False, color='red', lw=2, ls='--'))
        ax[1].set_title(f'green: blind estimate r={rb:.0f}  red: measured r={r_meas:.0f}')
        for a in ax: a.axis('off')
        plt.tight_layout(); plt.savefig(OUT / 'figs' / f'psf_L{L:02d}.png', dpi=80); plt.close()
    if L > 15 or L not in LEVELS: continue
    bg_cal, ps_cal = R.load(pbp), R.load(psp)
    for i, p in enumerate(ims):
        b = R.load(p); gt = R.load(ts / p.name); truth = norm(' '.join(lines_of(ts / p.name)))
        r = B.estimate_radius(b[0, 0].numpy().astype(np.float64), pf, pP)[0]; Lh = level_of(r)
        row = dict(level=L, id=p.name, r=float(r), L_hat=Lh)
        po = deblur(L, b - bg_cal); img = (po + ps_cal.to(DEV)).clamp(0, 1); row['oracle_acc'], _ = ocr(img, truth); row['oracle_psnr'] = psnr(img, gt)
        for mode in ['cal', 'camera', 'none']:
            bg = background(b, mode, bg_cal, r); pr = deblur(Lh, b - bg)
            paper = float(np.percentile(gt[0, 0].numpy(), 90)) if False else float(np.percentile(bg.numpy(), 50))
            img = (pr + (ps_cal.to(DEV) if mode == 'cal' else paper)).clamp(0, 1)
            row[f'{mode}_acc'], rd = ocr(img, truth); row[f'{mode}_psnr'] = psnr(img, gt)
            if mode == 'none' and i == 0: figs.append((L, b, bg, img.cpu(), gt, r, Lh, truth, rd))
        rows.append(row)
    sub = [r_ for r_ in rows if r_['level'] == L]
    log('L', L, 'exact', np.mean([r_['L_hat'] == L for r_ in sub]), {k: round(float(np.mean([r_[k] for r_ in sub])), 3) for k in sub[0] if k.endswith(('acc', 'psnr'))})
    json.dump(dict(table=table, psf=psf_rows, rows=rows), open(OUT / 'blind2.json', 'w'), indent=1)
for (L, b, bg, img, gt, r, Lh, truth, rd) in figs:
    fig, ax = plt.subplots(1, 5, figsize=(32, 5))
    for a_, im_, t_ in zip(ax, [b, bg, b - bg, img, gt], [f'input (true level {L}, unknown)', 'estimated background (no calibration)', f'photo - background; blind r={r:.0f} -> level {Lh}', 'blind deblurred\nOCR: ' + rd[:40], 'ground truth\n' + truth[:40]]):
        a_.imshow(im_[0, 0], cmap='gray'); a_.set_title(t_, fontsize=13); a_.axis('off')
    plt.tight_layout(); plt.savefig(OUT / 'figs' / f'blind_none_L{L:02d}.png', dpi=70); plt.close()
# ---------------- task 4: zoom ----------------
def zoom(t, s, fill):
    h, w = t.shape[-2:]; z = F.interpolate(t, scale_factor=s, mode='bilinear', align_corners=False); zh, zw = z.shape[-2:]
    if s >= 1: y0, x0 = (zh - h) // 2, (zw - w) // 2; return z[..., y0:y0 + h, x0:x0 + w]
    out = torch.full_like(t, fill); y0, x0 = (h - zh) // 2, (w - zw) // 2; out[..., y0:y0 + zh, x0:x0 + zw] = z; return out
def est_scale(y_ink):  # y_ink: background-removed photo (paper ~0, ink negative)
    a = (y_ink[0, 0].numpy() + 1).astype(np.float64); r_obs = B.estimate_radius(a, pf, pP)[0]
    p = SC.line_pitch(a); s_pitch = p / P0 if np.isfinite(p) else np.nan
    s_fit = SC.fit_scale(a, r_obs * 1.08, TEMPLATE)          # 1.08 = known underestimate of the blind radius on real kernels
    use_pitch = np.isfinite(s_pitch) and abs(np.log(s_pitch / s_fit)) < np.log(1.35)
    return (float(s_pitch) if use_pitch else float(s_fit)), float(s_pitch), float(s_fit), float(r_obs)
zrows = []
for L in [3, 7, 9, 12, 15]:
    pbp, psp, ims, ts = test_set(L); bg_cal, ps_cal = R.load(pbp), R.load(psp)
    for p in ims[:8]:
        b0 = R.load(p); g0 = R.load(ts / p.name); truth = norm(' '.join(lines_of(ts / p.name))); y0 = b0 - bg_cal
        for s in [0.5, 0.75, 1.0, 1.25, 1.5]:
            yz = zoom(y0, s, 0.0); gz = zoom(g0 - ps_cal, s, 0.0); s_hat, s_p, s_f, r_obs = est_scale(yz)
            row = dict(level=L, s=s, s_hat=s_hat, s_pitch=s_p, s_fit=s_f, r_obs=r_obs)
            for mode in ['naive', 'scale_aware']:
                yin = yz if mode == 'naive' else zoom(yz, 1 / s_hat, 0.0)
                r = B.estimate_radius((yin[0, 0].numpy() + 1).astype(np.float64), pf, pP)[0]; Ls = level_of(r)
                pr = deblur(Ls, yin).cpu()
                if mode == 'scale_aware': pr = zoom(pr, s_hat, 0.0)
                img = (pr + 0.9).clamp(0, 1); gt = (gz + 0.9).clamp(0, 1)
                row[f'{mode}_L'] = Ls; row[f'{mode}_psnr'] = psnr(img, gt); row[f'{mode}_acc'] = ocr(img.to(DEV), truth)[0]
            zrows.append(row)
        log('zoom', L, p.name[-15:], [(r_['s'], round(r_['s_hat'], 2), r_['naive_L'], r_['scale_aware_L'], round(r_['naive_acc'], 2), round(r_['scale_aware_acc'], 2)) for r_ in zrows[-5:]])
    json.dump(dict(table=table, psf=psf_rows, rows=rows, zoom=zrows, P0=P0), open(OUT / 'blind2.json', 'w'), indent=1)
log('DONE')
