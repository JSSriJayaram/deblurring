# Blind deblurring of HDC photos from levels 0-15 whose level is UNKNOWN (tasks 1, 3, 4).
#  Task 3: blind PSF (disk radius) estimate from the blurred photo alone; compared with the fitted kernel and the measured PSF photo (levels 0-19).
#  Task 1: level = nearest level in a radius table built ONLY from sharp TRAINING photos blurred with each level's fitted forward model;
#          optional refinement among the 3 nearest levels by reblur consistency (U-Net_L output, reblurred with model L, vs the photo).
#          Then deblur with that level's U-Net. Background: (a) the HDC calibration photo, or (b) fully blind (fitted paper-background surface).
#  Task 4: the same photos zoomed by s in {0.5, 0.75, 1.25, 1.5}; scale estimated from the text-line pitch, image resampled back, deblurred.
import sys, glob, json, re, time, random
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/blindpsf.py').parent; sys.path.insert(0, str(PK))
import hdc_restore as R, ocr_lib as O, blindpsf as B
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
def ocr_acc(img, truth):
    o = img[0, 0].cpu().numpy(); ink = np.clip(np.median(o) - o, 0, None)
    try: rd = norm(O.read(OCR, ink))
    except Exception: rd = ''
    return 1 - lev(rd, truth) / max(1, len(truth)), rd
# ---------------- models ----------------
def bundle_dir(L):
    p = PK / f'level_{L}'
    return p if (p / 'unet.pt').exists() else one(f'/kaggle/input/**/hdc2021-level{L}-unet-deblurring/**/unet.pt').parent
def has_model(L):
    try: bundle_dir(L); return True
    except AssertionError: return False
LEVELS = [L for L in range(16) if has_model(L)]; MODELS = {}
print('levels with a trained model:', LEVELS, flush=True)
def model(L):
    if L not in MODELS: MODELS[L] = R.load_bundle(bundle_dir(L), DEV)
    return MODELS[L]
def distort(blur, im):
    b_, _, h, w = im.shape; v = (w - h) // 2
    p_ = F.pad(im, (0, 0, v, v), mode='reflect')
    o = F.grid_sample(p_, blur.grid(False).expand(b_, -1, -1, -1), mode='bilinear', padding_mode='reflection', align_corners=False)
    return o[..., v:w - v, :]
# ---------------- data ----------------
def test_set(L):
    pbp = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); tb = pbp.parent; ts = Path(str(tb).replace('CAM02_blurred', 'CAM01_focused'))
    ims = sorted(p for p in tb.glob(f'*Step_{L}_*sample_*.tif') if not p.name.startswith('._'))
    return pbp, ts / pbp.name, ims, ts
train_sharp = sorted(p for p in glob.glob('/kaggle/input/**/step0/*/CAM01/*sample_*.tif', recursive=True) if '/._' not in p)
random.shuffle(train_sharp); train_sharp = train_sharp[:24]
log('train sharp photos', len(train_sharp))
SH = [R.load(p)[0, 0].numpy().astype(np.float64) for p in train_sharp]
pf, pP = B.sharp_prior(SH[:12])                       # sharp-text spectrum prior (training photos only)
# ---------------- radius table from training photos + fitted forward models ----------------
table = {}
with torch.no_grad():
    for L in LEVELS:
        blur, _ = model(L); k = blur.conv2d.weight; kn = k / k.sum()
        rs = []
        for s in SH[12:20]:
            x = torch.from_numpy(s).float()[None, None].to(DEV)
            # convolve with the normalised kernel (gain does not matter for the radius), then distort, + noise
            blur.conv2d.weight.data = kn; b = distort(blur, blur.conv2d(x)); blur.conv2d.weight.data = k
            b = b + torch.randn_like(b) * 0.01
            rs.append(B.estimate_radius(b[0, 0].cpu().numpy(), pf, pP)[0])
        table[L] = float(np.median(rs)); log('table', L, table[L], rs)
def nearest_levels(r, n=3): return sorted(LEVELS, key=lambda L: abs(np.log(r) - np.log(table[L])))[:n]
# ---------------- blind background ----------------
def blind_background(b):
    a = b[0, 0].cpu().numpy().astype(np.float64); hs, ws = a[::8, ::8].shape; sm = a[::8, ::8]
    yy, xx = np.mgrid[:hs, :ws]; yy = yy / hs * 2 - 1; xx = xx / ws * 2 - 1
    terms = [xx ** i * yy ** j for i in range(5) for j in range(5 - i)]; A = np.stack([t.ravel() for t in terms], 1)
    m = np.ones(sm.size, bool)
    for _ in range(6):
        c, *_ = np.linalg.lstsq(A[m], sm.ravel()[m], rcond=None); fit = A @ c; res = sm.ravel() - fit
        m = res > -0.5 * np.std(res[m])                # keep paper (bright) pixels, drop ink
    Yf, Xf = np.mgrid[:H, :W]; Yf = Yf / H * 2 - 1; Xf = Xf / W * 2 - 1
    full = sum(ci * (Xf ** i * Yf ** j) for ci, (i, j) in zip(c, [(i, j) for i in range(5) for j in range(5 - i)]))
    return torch.from_numpy(full).float()[None, None]
# ---------------- one image ----------------
@torch.no_grad()
def deblur(L, b, bg):
    blur, net = model(L); y = (b - bg).to(DEV); u = blur.undistort(y); p = net(u).float()
    return y, p
@torch.no_grad()
def reblur_err(L, y, p):
    blur, _ = model(L); r = distort(blur, blur.conv2d(p)); return float(((r - y) ** 2).mean() / (y ** 2).mean())
def blind_pipeline(b, bg_mode, bg_cal):
    r = B.estimate_radius(b[0, 0].numpy().astype(np.float64), pf, pP)[0]
    cands = nearest_levels(r); bg = bg_cal if bg_mode == 'cal' else blind_background(b)
    errs = {}
    for L in cands:
        y, p = deblur(L, b, bg); errs[L] = (reblur_err(L, y, p), p)
    L_rb = min(errs, key=lambda L: errs[L][0])
    return r, cands[0], L_rb, errs[L_rb][1], bg
rows = []; psf_rows = []; examples = []
for L in range(20):
    pbp, psp, ims, ts = test_set(L)
    # ---- task 3: PSF estimate vs measured PSF photo ----
    pbi, psi = R.load(pbp)[0, 0].numpy(), R.load(psp)[0, 0].numpy()
    d = np.clip(np.median(pbi) - pbi, 0, None) if False else None
    rs = [B.estimate_radius(R.load(p)[0, 0].numpy().astype(np.float64), pf, pP)[0] for p in ims[:10]]
    # measured PSF photo: the blurred image of a small bright dot; its bright disk is the PSF
    ps_ = pbi - np.median(pbi); ps_ = np.clip(ps_, 0, None); thr = ps_ > 0.5 * np.percentile(ps_, 99.99)
    r_meas = float(np.sqrt(thr.sum() / np.pi))
    psf_rows.append(dict(level=L, r_blind_median=float(np.median(rs)), r_blind_all=rs, r_measured_psf_photo=r_meas, nearest_level=nearest_levels(np.median(rs))[0] if L < 16 else None))
    log('PSF', psf_rows[-1])
    if L > 15 or L not in LEVELS: continue
    bg_cal = R.load(pbp); ps_cal = R.load(psp)
    for i, p in enumerate(ims):
        b = R.load(p); gt = R.load(ts / p.name); truth = norm(' '.join(lines_of(ts / p.name)))
        row = dict(level=L, id=p.name)
        # oracle: true level + calibration photo (the standard HDC setting)
        _, po = deblur(L, b, bg_cal); img = (po + ps_cal.to(DEV)).clamp(0, 1)
        row['oracle_psnr'] = float(10 * np.log10(1 / ((img.cpu() - gt) ** 2).mean())); row['oracle_acc'] = ocr_acc(img, truth)[0]
        for mode in ['cal', 'blind']:
            r, L_r, L_rb, pb_, bg = blind_pipeline(b, mode, bg_cal)
            img = (pb_ + (ps_cal.to(DEV) if mode == 'cal' else (bg.to(DEV) + (ps_cal - bg_cal).to(DEV)))).clamp(0, 1) if mode == 'cal' else (pb_ + bg.to(DEV) + 0.0).clamp(0, 1)
            if mode == 'blind':  # fully blind output: restored ink on the estimated paper level (sharp-camera paper ~ blurred paper brightness)
                img = (pb_ + float(bg.median())).clamp(0, 1)  # paper level taken from the photo itself
            acc, rd = ocr_acc(img, truth)
            row[f'{mode}_r'] = float(r); row[f'{mode}_L_radius'] = L_r; row[f'{mode}_L'] = L_rb
            row[f'{mode}_psnr'] = float(10 * np.log10(1 / ((img.cpu() - gt) ** 2).mean())); row[f'{mode}_acc'] = acc
            if mode == 'blind' and i < 2: examples.append((L, p.name, b, img.cpu(), gt, r, L_rb, truth, rd))
        rows.append(row)
    sub = [r for r in rows if r['level'] == L]
    log('L', L, {k: round(float(np.mean([r[k] for r in sub])), 3) for k in sub[0] if k not in ('level', 'id')})
    json.dump(dict(table=table, psf=psf_rows, rows=rows), open(OUT / 'blind.json', 'w'), indent=1)
# ---------------- task 4: zoom ----------------
def zoom(t, s, fill):
    h, w = t.shape[-2:]; z = F.interpolate(t, scale_factor=s, mode='bilinear', align_corners=False); zh, zw = z.shape[-2:]
    if s >= 1: y0, x0 = (zh - h) // 2, (zw - w) // 2; return z[..., y0:y0 + h, x0:x0 + w]
    out = torch.full_like(t, fill); y0, x0 = (h - zh) // 2, (w - zw) // 2; out[..., y0:y0 + zh, x0:x0 + zw] = z; return out
def line_pitch(img):
    a = img[0, 0].numpy(); prof = np.median(a) - a.mean(1); prof = prof - prof.mean()
    ac = np.correlate(prof, prof, 'full')[len(prof) - 1:]; ac /= ac[0]
    lo = 60; k = lo + int(np.argmax(ac[lo:700])); return float(k)
P0 = float(np.median([line_pitch(R.load(p)) for p in train_sharp[:12]])); log('reference line pitch (sharp training photos)', P0)
zrows = []
for L in [3, 7, 12, 15]:
    pbp, psp, ims, ts = test_set(L); bg_cal = R.load(pbp); ps_cal = R.load(psp)
    for p in ims[:10]:
        b0 = R.load(p); g0 = R.load(ts / p.name); truth = norm(' '.join(lines_of(ts / p.name)))
        y0 = b0 - bg_cal                                  # work on background-removed photo (paper = 0) so zoom-out padding is neutral
        for s in [0.5, 0.75, 1.0, 1.25, 1.5]:
            yz = zoom(y0, s, 0.0); gz = zoom(g0 - ps_cal, s, 0.0)
            row = dict(level=L, s=s)
            pitch = line_pitch(-yz + 1); s_hat = pitch / P0 if False else None
            # scale estimate from the blurred photo's line pitch relative to the same measure on unzoomed blurred photos is not allowed (unknown);
            # we use the pitch of the sharp-camera layout P0, measured on blurred text lines (pitch survives blur)
            s_hat = float(pitch / P0); row['s_hat'] = s_hat
            for mode in ['naive', 'scale_aware']:
                if mode == 'naive': yin = yz
                else: yin = zoom(yz, 1 / s_hat, 0.0)
                r = B.estimate_radius((yin + 0.9)[0, 0].numpy().astype(np.float64), pf, pP)[0]; Ls = nearest_levels(r)[0]
                blur, net = model(Ls)
                with torch.no_grad(): pr = net(blur.undistort(yin.to(DEV))).float().cpu()
                if mode == 'scale_aware': pr = zoom(pr, s_hat, 0.0)
                img = (pr + 0.9).clamp(0, 1); gt = (gz + 0.9).clamp(0, 1)
                row[f'{mode}_L'] = Ls; row[f'{mode}_psnr'] = float(10 * np.log10(1 / ((img - gt) ** 2).mean())); row[f'{mode}_acc'] = ocr_acc(img.to(DEV), truth)[0] if s >= 1 or True else None
            zrows.append(row)
        log('zoom', L, p.name, [(r['s'], round(r['s_hat'], 2), r['naive_L'], r['scale_aware_L'], round(r['naive_acc'], 2), round(r['scale_aware_acc'], 2)) for r in zrows[-5:]])
    json.dump(dict(table=table, psf=psf_rows, rows=rows, zoom=zrows, P0=P0), open(OUT / 'blind.json', 'w'), indent=1)
# ---------------- figures ----------------
for (L, name, b, img, gt, r, Lh, truth, rd) in examples[::2]:
    fig, ax = plt.subplots(1, 4, figsize=(26, 5))
    ax[0].imshow(b[0, 0], cmap='gray'); ax[0].set_title(f'input (true level {L}, unknown to the method)')
    yy, xx = np.mgrid[-260:261, -260:261]; ax[1].imshow((np.hypot(yy, xx) <= r), cmap='gray'); ax[1].set_title(f'estimated PSF: disk r = {r:.1f} px -> level {Lh}')
    ax[2].imshow(img[0, 0], cmap='gray', vmin=0, vmax=1); ax[2].set_title('blind deblurred\nOCR: ' + rd[:45])
    ax[3].imshow(gt[0, 0], cmap='gray', vmin=0, vmax=1); ax[3].set_title('ground truth\n' + truth[:45])
    for a in ax: a.axis('off')
    plt.tight_layout(); plt.savefig(OUT / 'figs' / f'blind_L{L:02d}.png', dpi=80); plt.close()
log('DONE')
