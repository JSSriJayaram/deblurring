import os; os.environ.setdefault('PRETRAIN_SAMPLES','0'); os.environ.setdefault('FT_EPOCHS','24'); os.environ.setdefault('FT_LR','3e-5'); os.environ.setdefault('FWD_EPOCHS','1')
BETA = float(os.environ.get('BETA', '0.05'))  # weight of the recognition (CTC) loss
# Recognition-aware fine-tuning: start from the trained level-15 U-Net and add BETA * CTC(frozen CRNN(output), true text).
# v3-curriculum: U-Net initialised from the previous level, short digit-rich synthetic warm-up, then real fine-tuning. v3: v1 + digit-rich synthetic samples mixed into real fine-tuning (real training photos of levels>=10 have no digits; tests do)
# HDC2021 level deblurring on Kaggle, ported from the level-5 pipeline (scripts 01-12):
# split -> BlurOp forward fit -> synthetic text pretraining -> real fine-tuning -> external test.
# Train data: kernel output srijayaram/hdc2021-step15-training-data (200 pairs).
# Test data: official HDC2021 test set (40 step15 pairs, never used for fitting/selection).
import glob, json, math, os, random, re, string, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

LEVEL = 15
SEED = 1234
FWD_EPOCHS = int(os.environ.get('FWD_EPOCHS', 20))
PRETRAIN_SAMPLES = int(os.environ.get('PRETRAIN_SAMPLES', 4000))
FT_EPOCHS = int(os.environ.get('FT_EPOCHS', 50))
H, W, K = 1460, 2360, 701
OUT = Path('/kaggle/working/level15_recog'); OUT.mkdir(parents=True, exist_ok=True)
for d in ['checkpoints', 'test_outputs', 'validation_outputs']: (OUT / d).mkdir(exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEV = torch.device('cuda')
torch.backends.cudnn.benchmark = True
import sys
PACK = Path(sorted(glob.glob('/kaggle/input/**/ocr_lib.py', recursive=True), key=len)[0]).parent; sys.path.insert(0, str(PACK)); import ocr_lib as O
CRNN = O.load(PACK / 'crnn_robust.pt', 'crnn', DEV)
for _p in CRNN.parameters(): _p.requires_grad_(False)
CIDX = {c: i + 1 for i, c in enumerate(O.CHARS)}
STATUS = {}
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
def status(**k):
    STATUS.update(k); (OUT / 'status.json').write_text(json.dumps(STATUS, indent=2))

# ---------------- data ----------------
import matplotlib
def find_font(names):
    for n in names:
        for root in ['/usr/share/fonts', '/usr/share/opentype', '/usr/share/texmf', '/usr/local/lib/python3*/dist-packages/matplotlib/mpl-data/fonts', '/usr/lib/python3*/dist-packages/matplotlib/mpl-data/fonts']:
            hits = glob.glob(f'{root}/**/{n}', recursive=True)
            if hits: return Path(hits[0])
    raise FileNotFoundError(names)
FONT_FILES = {'Times': find_font(['LiberationSerif-Regular.ttf', 'NimbusRoman-Regular.otf', 'DejaVuSerif.ttf']),
              'Verdana': find_font(['DejaVuSans.ttf', 'LiberationSans-Regular.ttf', 'NimbusSans-Regular.otf'])}
log('FONTS', FONT_FILES)
for _f in FONT_FILES.values(): ImageFont.truetype(str(_f), 40).getbbox('Ag')
def find_one(pattern):
    hits = [p for p in glob.glob(pattern, recursive=True) if '/._' not in p and '__MACOSX' not in p]
    assert hits, pattern
    return Path(sorted(hits, key=len)[0])
TRAIN_ROOT = find_one('/kaggle/input/**/step15/Times/CAM01').parents[1]
TPB = find_one('/kaggle/input/**/CAM02_blurred/**/*Step_15_PSF.tif'); TB = TPB.parent
TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused')); TEST_ROOT = TB
log('TRAIN_ROOT', TRAIN_ROOT, 'TEST_ROOT', TEST_ROOT)

def load(path):
    with Image.open(path) as im:
        a = np.asarray(im.point(lambda v: v * (1.0 / 256.0)).convert('L'), dtype=np.uint8)
    assert a.shape == (H, W), (path, a.shape)
    return a
def t(a):  # uint8 HxW -> float tensor 1x1xHxW in [0,1]
    return torch.from_numpy(a.astype(np.float32) / 255.0)[None, None]
def sample_no(n): return int(re.search(r'sample_(\d+)', n).group(1))

pairs = {}
for font in ['Times', 'Verdana']:
    rows = []
    for p in sorted((TRAIN_ROOT / font / 'CAM01').glob('*sample_*.tif')):
        if p.name.startswith('._'): continue
        b = TRAIN_ROOT / font / 'CAM02' / p.name
        rows.append(dict(id=f'{font.lower()}_{sample_no(p.name):04d}', font=font, sharp=p, blurred=b, text=p.with_suffix('.txt')))
    assert len(rows) == 100, (font, len(rows))
    random.Random(SEED + len(pairs)).shuffle(rows)
    pairs[font] = rows
split = {'train': [], 'validation': [], 'internal_test': []}
for font, rows in pairs.items():  # same protocol as level 5: 89 / 10 / 1 per font
    split['train'] += rows[:89]; split['validation'] += rows[89:99]; split['internal_test'] += rows[99:]
(OUT / 'split.json').write_text(json.dumps({k: [r['id'] for r in v] for k, v in split.items()}, indent=2))
log('split', {k: len(v) for k, v in split.items()})

PSF_S = load(find_one(str(TRAIN_ROOT / 'Times' / 'CAM01' / '*_PSF.tif')))
PSF_B = load(find_one(str(TRAIN_ROOT / 'Times' / 'CAM02' / '*_PSF.tif')))
cache = {}
def get(r):
    if r['id'] not in cache: cache[r['id']] = (load(r['sharp']), load(r['blurred']))
    return cache[r['id']]
t0 = time.time()
for r in split['train'] + split['validation']: get(r)
log('cached', len(cache), 'pairs in', round(time.time() - t0), 's')
psf_s, psf_b = t(PSF_S).to(DEV), t(PSF_B).to(DEV)

# Geometry calibration: measure each real training line (height, width, centre, ink darkness) and render
# the same true text at full resolution, so synthetic size and width match the photographs.
def line_bands(dark):
    ink = dark > max(0.15, 0.35 * float(np.percentile(dark, 99.9)))
    rows = np.where(ink.sum(1) > 15)[0]
    if len(rows) == 0: return [], ink
    groups = np.split(rows, np.where(np.diff(rows) > 8)[0] + 1)
    bands = []
    for g in groups:
        if g[-1] - g[0] < 12: continue
        cols = np.where(ink[g[0]:g[-1] + 1].sum(0) > 1)[0]
        bands.append((g[0], g[-1] + 1, cols[0], cols[-1] + 1))
    return bands, ink
def render_line(text, font_file, size, xscale=1.0):
    f = ImageFont.truetype(str(font_file), size); l, tp, r, bt = f.getbbox(text)
    im = Image.new('L', (r - l + 8, bt - tp + 8), 0); ImageDraw.Draw(im).text((4 - l, 4 - tp), text, font=f, fill=255)
    if xscale != 1.0: im = im.resize((max(1, round(im.width * xscale)), im.height), Image.Resampling.BICUBIC)
    a = np.asarray(im, np.float32) / 255; ys, xs = np.where(a > 0.35)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
GEOM = {}
CHARS = set()
for font in ['Times', 'Verdana']:
    meas = []
    for r in [x for x in split['train'] if x['font'] == font]:
        sh, _ = get(r); dark = (PSF_S.astype(np.float32) - sh.astype(np.float32)) / 255
        lines = [x for x in Path(r['text']).read_text(errors='ignore').splitlines() if x.strip()]
        CHARS.update(''.join(lines).replace(' ', ''))
        bands, ink = line_bands(dark)
        if len(bands) != len(lines): continue
        for (y0, y1, x0, x1), txt in zip(bands, lines):
            lvl = float(np.median(dark[y0:y1, x0:x1][ink[y0:y1, x0:x1]]))
            meas.append(dict(txt=txt.strip(), h=y1 - y0, w=x1 - x0, cy=(y0 + y1) / 2, cx=(x0 + x1) / 2, ink=lvl))
    assert len(meas) >= 60, (font, len(meas))
    ref = 100
    hr = np.median([m['h'] / render_line(m['txt'], FONT_FILES[font], ref).shape[0] for m in meas[:150]])
    size = max(10, int(round(ref * hr)))
    xs = float(np.median([m['w'] / render_line(m['txt'], FONT_FILES[font], size).shape[1] for m in meas[:150]]))
    chk_h = np.median([abs(render_line(m['txt'], FONT_FILES[font], size).shape[0] / m['h'] - 1) for m in meas[150:]])
    chk_w = np.median([abs(render_line(m['txt'], FONT_FILES[font], size, xs).shape[1] / m['w'] - 1) for m in meas[150:]])
    cys = sorted(np.median([m['cy'] for m in meas if abs(m['cy'] - c) < 120]) for c in np.percentile([m['cy'] for m in meas], [10, 50, 90]))
    GEOM[font] = dict(size=size, xscale=xs, line_centres=[float(c) for c in cys], cx=float(np.median([m['cx'] for m in meas])),
                      ink=float(np.median([m['ink'] for m in meas])), lines_measured=len(meas),
                      heldout_median_height_error=float(chk_h), heldout_median_width_error=float(chk_w))
    log('GEOMETRY', font, GEOM[font])
(OUT / 'geometry_calibration.json').write_text(json.dumps(GEOM, indent=2))
CHARS = ''.join(sorted(CHARS | set(string.digits)))
# ---------------- forward model (04_forward_operator.py) ----------------
class FFTConv2d(nn.Module):
    def __init__(s, k=K):
        super().__init__(); s.k = k; s.p = k // 2; s.weight = nn.Parameter(torch.zeros(1, 1, k, k))
    def forward(s, x):
        x = F.pad(x, (s.p,) * 4, mode='reflect'); ph, pw = x.shape[-2:]
        kp = F.pad(s.weight, (0, pw - s.k, 0, ph - s.k))
        y = torch.fft.irfftn(torch.fft.rfftn(x, dim=(-2, -1)) * torch.conj(torch.fft.rfftn(kp, dim=(-2, -1))), s=(ph, pw), dim=(-2, -1))
        return y[..., :ph - s.k + 1, :pw - s.k + 1].contiguous()
class BlurOp(nn.Module):
    def __init__(s, n=W, rd=(0.2, 0.2), fac=1e-3):
        super().__init__(); s.n = n; s.conv2d = FFTConv2d()
        s.register_buffer('rd_fac', torch.tensor(fac)); s.rd_params = nn.Parameter(fac * torch.tensor(rd))
        g = torch.linspace(-1, 1, n); gx, gy = torch.meshgrid(g, g, indexing='ij')
        s.register_buffer('gx', gx[None]); s.register_buffer('gy', gy[None]); s.register_buffer('rad', torch.sqrt(gx ** 2 + gy ** 2)[None])
    def grid(s, inv):
        f = 1 + s.rd_params[0] / s.rd_fac * s.rad ** 2 + s.rd_params[1] / s.rd_fac * s.rad ** 4
        x, y = (s.gx / f, s.gy / f) if inv else (s.gx * f, s.gy * f)
        return torch.cat([x[..., None], y[..., None]], -1).transpose(1, 2)
    def warp(s, im, inv):
        b, _, h, w = im.shape; v = (w - h) // 2
        p = F.pad(im, (0, 0, v, v), mode='reflect')
        o = F.grid_sample(p, s.grid(inv).expand(b, -1, -1, -1), mode='bilinear', padding_mode='reflection', align_corners=False)
        return o[..., v:w - v, :]
    def distort(s, im): return s.warp(im, False)
    def undistort(s, im): return s.warp(im, True)
    def forward(s, x): return s.distort(s.conv2d(x))

def fwd_loss(p, y): return 1e-4 * (p - y).square().sum() / p.shape[0]
def shifted(r):
    s, b = get(r); return t(s).to(DEV) - psf_s, t(b).to(DEV) - psf_b

fwd_path = OUT / 'checkpoints' / 'forward_best.pt'
blur = BlurOp().to(DEV)
status(stage='kernel_estimate')
# Closed-form Wiener/least-squares kernel from all training pairs: h = sum conj(S)B / (sum |S|^2 + lam)
num = torch.zeros(H, W // 2 + 1, dtype=torch.complex64, device=DEV); den = torch.zeros(H, W // 2 + 1, device=DEV)
with torch.no_grad():
    for r in split['train']:
        sh, bl = shifted(r); FS = torch.fft.rfft2(sh[0, 0]); FB = torch.fft.rfft2(bl[0, 0])
        num += torch.conj(FS) * FB; den += FS.abs() ** 2
    h = torch.fft.irfft2(num / (den + 1e-3 * den.mean()), s=(H, W))
    idx_y = (-torch.arange(-K // 2 + 1, K // 2 + 1, device=DEV)) % H; idx_x = (-torch.arange(-K // 2 + 1, K // 2 + 1, device=DEV)) % W
    cand = h[idx_y][:, idx_x].clamp(min=0)
    def floss(w):
        blur.conv2d.weight.copy_(w[None, None]); return float(np.mean([fwd_loss(blur(a_), b_).item() for a_, b_ in map(shifted, split['validation'][:6])]))
    ident = torch.zeros(K, K, device=DEV); ident[K // 2, K // 2] = 1
    options = {'identity': ident, 'wiener': cand / cand.sum().clamp(min=1e-8), 'wiener_flipped': cand.flip(0, 1) / cand.sum().clamp(min=1e-8)}
    yy, xx = torch.meshgrid(torch.arange(K, device=DEV) - K // 2, torch.arange(K, device=DEV) - K // 2, indexing='ij'); rr = torch.sqrt((yy ** 2 + xx ** 2).float())
    for rad in [2, 4, 6, 8, 12, 16, 20, 25, 30, 40, 50, 60, 70, 80, 95, 110, 130, 150, 175, 200, 230, 260, 300, 340]:
        d = (rad + 0.5 - rr).clamp(0, 1); options[f'disk_{rad}'] = d / d.sum()
    scores = {k: floss(v) for k, v in options.items()}; log('KERNEL candidates (val loss)', scores)
    best_k = min(scores, key=scores.get); blur.conv2d.weight.copy_(options[best_k][None, None])
    kk = blur.conv2d.weight[0, 0].abs(); c = K // 2
    log('KERNEL chosen', best_k, 'mass', float(kk.sum()), 'mass within r16/64/128', [round(float(kk[c - r:c + r + 1, c - r:c + r + 1].sum() / kk.sum()), 3) for r in (16, 64, 128)])
opt = torch.optim.Adam(blur.parameters(), lr=2e-6, eps=1e-5)
best = float('inf'); hist = []
status(stage='distortion_fit')
for ep in range(1, FWD_EPOCHS + 1):
    t0 = time.time(); blur.train(); tl = []
    for r in random.sample(split['train'], len(split['train'])):
        s_, b_ = shifted(r); opt.zero_grad(set_to_none=True)
        l = fwd_loss(blur(s_), b_); l.backward(); opt.step(); tl.append(l.item())
        with torch.no_grad(): blur.conv2d.weight.clamp_(min=0)
    blur.eval()
    with torch.no_grad(): vl = float(np.mean([fwd_loss(blur(a_), b_).item() for a_, b_ in map(shifted, split['validation'])]))
    hist.append(dict(epoch=ep, train=float(np.mean(tl)), val=vl, rd=(blur.rd_params / blur.rd_fac).tolist(), sec=round(time.time() - t0)))
    log('FORWARD', hist[-1])
    if vl < best: best = vl; torch.save({'epoch': ep, 'state': blur.state_dict(), 'kernel_init': best_k}, fwd_path)
(OUT / 'forward_history.json').write_text(json.dumps(hist, indent=2))
ck = torch.load(fwd_path, weights_only=False); blur.load_state_dict(ck['state']); blur.eval()
for p in blur.parameters(): p.requires_grad_(False)
_fw = torch.load(PACK / 'forward.pt', map_location=DEV, weights_only=False)
with torch.no_grad(): blur.conv2d.weight.copy_(_fw['kernel'].float().to(DEV)[None, None]); blur.rd_params.copy_(_fw['rd_params'].to(DEV))
log('selected forward epoch', ck['epoch'], 'then loaded deployed forward.pt')
np.save(OUT / 'checkpoints' / f'kernel_level{LEVEL:02d}.npy', blur.conv2d.weight.detach().cpu().numpy()[0, 0].astype(np.float32))

# ---------------- U-Net (09_unet_level5.py) ----------------
class CB(nn.Sequential):
    def __init__(s, a, b):
        super().__init__(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(min(8, b), b), nn.LeakyReLU(0.1, True), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(min(8, b), b), nn.LeakyReLU(0.1, True))
class UNet(nn.Module):
    def __init__(s, b=int(os.environ.get('UNET_BASE', 16))):
        super().__init__(); s.ip = nn.AvgPool2d(2); s.pool = nn.MaxPool2d(2)
        s.e1, s.e2, s.e3, s.e4, s.br = CB(1, b), CB(b, 2 * b), CB(2 * b, 4 * b), CB(4 * b, 8 * b), CB(8 * b, 16 * b)
        s.u4, s.d4 = nn.ConvTranspose2d(16 * b, 8 * b, 2, 2), CB(16 * b, 8 * b)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), CB(8 * b, 4 * b)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), CB(4 * b, 2 * b)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), CB(2 * b, b)
        s.rs, s.o = nn.ConvTranspose2d(b, b, 2, 2), nn.Conv2d(b, 1, 1)
    @staticmethod
    def m(x, r): return x if x.shape[-2:] == r.shape[-2:] else F.interpolate(x, size=r.shape[-2:], mode='bilinear', align_corners=False)
    def forward(s, x):
        size = x.shape[-2:]; x = s.ip(x)
        e1 = s.e1(x); e2 = s.e2(s.pool(e1)); e3 = s.e3(s.pool(e2)); e4 = s.e4(s.pool(e3)); br = s.br(s.pool(e4))
        d = s.d4(torch.cat([s.m(s.u4(br), e4), e4], 1)); d = s.d3(torch.cat([s.m(s.u3(d), e3), e3], 1))
        d = s.d2(torch.cat([s.m(s.u2(d), e2), e2], 1)); d = s.d1(torch.cat([s.m(s.u1(d), e1), e1], 1))
        return F.interpolate(s.o(s.m(s.rs(d), x)), size=size, mode='bilinear', align_corners=False)
net = UNet().to(DEV)
net.load_state_dict(torch.load(PACK / 'unet.pt', map_location=DEV, weights_only=False)['state']); log('INIT_FROM deployed level-15 unet.pt')
def restore(b_shift): return net(blur.undistort(b_shift))
def dl(p, y): return (p - y).abs().mean() + 0.1 * (p - y).square().mean()

# ---------------- synthetic pretraining (07 + 10) ----------------
def make_sharp(rng):
    font = rng.choice(['Times', 'Verdana']); g = GEOM[font]
    canvas = np.zeros((H, W), np.float32)
    for cy in g['line_centres']:
        n = rng.randint(9, 13); txt = [rng.choice(CHARS) for _ in range(n)]
        for k in rng.sample(range(n), max(2, int(n * 0.35))): txt[k] = rng.choice(string.digits)  # at least ~35% digits
        txt = ''.join(txt)
        sz, xsc = max(8, int(g['size'] * rng.uniform(0.97, 1.03))), g['xscale'] * rng.uniform(0.97, 1.03)
        a = render_line(txt, FONT_FILES[font], sz, xsc)
        while a.shape[1] > W - 80 and len(txt) > 3:
            txt = txt[:-1]; a = render_line(txt, FONT_FILES[font], sz, xsc)
        h, w = a.shape; y = int(cy - h / 2 + rng.uniform(-25, 25)); x = int(g['cx'] - w / 2 + rng.uniform(-120, 120))
        y = min(max(y, 0), H - h); x = min(max(x, 0), W - w); w = min(w, W - x)
        canvas[y:y + h, x:x + w] = np.maximum(canvas[y:y + h, x:x + w], a[:, :w])
    lvl = g['ink'] * rng.uniform(0.9, 1.1)
    return torch.from_numpy(-lvl * canvas)[None, None].to(DEV)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4); scaler = torch.amp.GradScaler('cuda')
rng = random.Random(SEED); status(stage='synthetic_pretrain'); losses = []
for i in range(1, PRETRAIN_SAMPLES + 1):
    s = make_sharp(rng)
    with torch.no_grad():
        b = blur(s); b = b * (1 + torch.randn_like(b) * math.sqrt(1e-3))
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.float16): l = dl(restore(b), s)
    scaler.scale(l).backward(); scaler.step(opt); scaler.update(); losses.append(l.item())
    if i % 250 == 0: log('SYNTHETIC', i, float(np.mean(losses[-250:]))); status(stage='synthetic_pretrain', done=i)
torch.save(net.state_dict(), OUT / 'checkpoints' / 'unet_pretrain.pt')

# ---------------- recognition loss ----------------
from scipy import ndimage
def seg_boxes(ink, n=3):  # same line finder as ocr_lib.segment, returning boxes
    sm = ndimage.gaussian_filter(ink, 3); prof = ndimage.uniform_filter1d(sm.sum(1), 9)
    on = prof > 0.2 * prof.max(); runs = []; y = 0
    while y < len(on):
        if on[y]:
            y0 = y
            while y < len(on) and on[y]: y += 1
            runs.append([y0, y])
        y += 1
    merged = []
    for r_ in runs:
        if merged and r_[0] - merged[-1][1] < 12: merged[-1][1] = r_[1]
        else: merged.append(r_)
    merged = [r_ for r_ in merged if r_[1] - r_[0] > 15]
    if len(merged) > n: merged = sorted(sorted(merged, key=lambda r_: -prof[r_[0]:r_[1]].sum())[:n])
    if len(merged) != n: return None
    out = []
    for y0, y1 in merged:
        h = y1 - y0; m = int(0.35 * h); ya, yb = max(0, y0 - m), min(ink.shape[0], y1 + m)
        col = sm[ya:yb].sum(0); xs = np.nonzero(col > 0.08 * col.max())[0]
        out.append((ya, yb, max(0, xs.min() - 25), min(ink.shape[1], xs.max() + 25)))
    return out
BOXES = {}
def ctc_term(p, s, r):
    if r['id'] not in BOXES:
        lines = [x.strip() for x in Path(r['text']).read_text(errors='ignore').splitlines() if x.strip()]
        bx = seg_boxes(np.clip(-s[0, 0].float().cpu().numpy(), 0, None))
        BOXES[r['id']] = (bx, lines) if bx is not None and len(bx) == len(lines) else (None, None)
    bx, lines = BOXES[r['id']]
    if bx is None: return None
    ink = (-p[0, 0].float()).clamp(min=0); xs, ws, tg, tl = [], [], [], []
    for (ya, yb, xa, xb), txt in zip(bx, lines):
        c = ink[ya:yb, xa:xb]; sc = torch.quantile(c.detach().flatten()[::3], 0.995).clamp(min=1e-3)
        c = (c / sc).clamp(0, 1); h, w = c.shape; nw = int(max(16, min(O.WMAX, round(w * O.LH / h))))
        t_ = F.interpolate(c[None, None], size=(O.LH, nw), mode='bilinear', align_corners=False)[0]
        xs.append(F.pad(t_, (0, O.WMAX - nw))); ws.append(nw)
        ids = [CIDX[ch] for ch in txt.replace(' ', '') if ch in CIDX]; tg += ids; tl.append(len(ids))
    with torch.backends.cudnn.flags(enabled=False):  # cuDNN LSTM backward needs train mode; keep the CRNN in eval
        lg = CRNN(torch.stack(xs)).float().log_softmax(-1)
    Tn = torch.tensor([max(1, math.ceil(w / 4)) for w in ws]); 
    return F.ctc_loss(lg.transpose(0, 1), torch.tensor(tg, device=DEV), Tn, torch.tensor(tl), reduction='mean', zero_infinity=True)
def norm_s(x): return ' '.join(x.split())
def lev_(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def val_read_acc():  # recognition-aware model selection: CRNN character accuracy on the real validation photos
    net.eval(); acc = []
    with torch.no_grad():
        for r in split['validation']:
            s, b = shifted(r)
            with torch.autocast('cuda', dtype=torch.float16): p = restore(b).float()
            img = (p + psf_s).clamp(0, 1)[0, 0].cpu().numpy(); ink = np.clip(np.median(img) - img, 0, None)
            truth = norm_s(' '.join(x.strip() for x in Path(r['text']).read_text(errors='ignore').splitlines() if x.strip()))
            acc.append(1 - lev_(norm_s(O.read(CRNN, ink)), truth) / max(1, len(truth)))
    return float(np.mean(acc))
log('validation CRNN accuracy before recognition fine-tuning', val_read_acc())
# ---------------- real fine-tuning (11) ----------------
opt = torch.optim.AdamW(net.parameters(), lr=float(os.environ.get('FT_LR', 1e-4)))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FT_EPOCHS)
best = float('inf'); hist = []; best_path = OUT / 'checkpoints' / 'unet_best.pt'
def val_loss():
    net.eval(); v = []
    with torch.no_grad():
        for r in split['validation']:
            s, b = shifted(r)
            with torch.autocast('cuda', dtype=torch.float16): v.append(dl(restore(b), s).item())
    return float(np.mean(v))
MIX = float(os.environ.get('MIX', 0.5)); SYN_W = float(os.environ.get('SYN_W', 1.0))
_vr = random.Random(999); SYN_VAL = [make_sharp(_vr) for _ in range(12)]
with torch.no_grad(): SYN_VAL = [(s_, blur(s_)) for s_ in SYN_VAL]
def syn_val():  # digit-rich synthetic validation, so selection does not reward forgetting digits
    net.eval(); v = []
    with torch.no_grad():
        for s_, b_ in SYN_VAL:
            with torch.autocast('cuda', dtype=torch.float16): v.append(dl(restore(b_), s_).item())
    return float(np.mean(v))
v0 = val_loss(); log('validation loss after synthetic pretraining', v0, 'synthetic val', syn_val())
for ep in range(1, FT_EPOCHS + 1):
    status(stage='finetune', epoch=ep); net.train(); tl = []; ctl = []; t0 = time.time()
    for r in random.sample(split['train'], len(split['train'])):
        s, b = shifted(r)
        flip = random.random() < 0.5
        if flip: s, b = s.flip(-1), b.flip(-1)  # mirror: text reads backwards, so no CTC on this step
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            p_ = restore(b); l = dl(p_, s)
            if BETA > 0 and not flip:
                c_ = ctc_term(p_, s, r)
                if c_ is not None: l = l + BETA * c_; ctl.append(c_.item())
        scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tl.append(l.item())
        if random.random() < MIX:  # rehearsal step on a digit-rich synthetic sample
            s2 = make_sharp(rng)
            with torch.no_grad(): b2 = blur(s2); b2 = b2 * (1 + torch.randn_like(b2) * math.sqrt(1e-3))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16): l2 = dl(restore(b2), s2)
            scaler.scale(l2).backward(); scaler.step(opt); scaler.update()
    sched.step(); va = val_read_acc(); v = -va
    hist.append(dict(epoch=ep, train=float(np.mean(tl)), ctc=float(np.mean(ctl)) if ctl else None, val_pixel=val_loss(), val_crnn_acc=va, sec=round(time.time() - t0))); log('FINETUNE', hist[-1])
    if v < best: best = v; torch.save({'epoch': ep, 'state': net.state_dict(), 'val': v}, best_path)
(OUT / 'finetune_history.json').write_text(json.dumps(hist, indent=2))
ck = torch.load(best_path, weights_only=False); net.load_state_dict(ck['state']); net.eval()
log('selected fine-tune epoch', ck['epoch'], 'val', ck['val'])

# ---------------- evaluation ----------------
try:
    import pytesseract; pytesseract.get_tesseract_version(); HAVE_OCR = True
except Exception as e:
    HAVE_OCR = False; log('OCR unavailable:', e)
def norm(s): return ' '.join(s.split())
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def cer(img_u8, truth):
    if not HAVE_OCR: return None
    txt = pytesseract.image_to_string(Image.fromarray(img_u8), config='--psm 6')
    a = norm(truth); return lev(norm(txt), a) / max(1, len(a))
def psnr(p, y): return float(10 * np.log10(1 / max(float(((p - y) ** 2).mean()), 1e-12)))
def u8(x): return (x.clamp(0, 1)[0, 0].float().cpu().numpy() * 255 + 0.5).astype(np.uint8)
def evaluate(rows, psf_s_, psf_b_, folder, root_txt=None):
    res = []
    for r in rows:
        s, b = t(load(r['sharp'])).to(DEV), t(load(r['blurred'])).to(DEV)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): p = restore(b - psf_b_).float()
        out = (p + psf_s_).clamp(0, 1); truth = Path(r['text']).read_text(errors='ignore')
        o8, b8, s8 = u8(out), u8(b), u8(s)
        Image.fromarray(o8).save(folder / f"{r['id']}_deblurred.png")
        gap = np.full((H, 40), 255, np.uint8); Image.fromarray(np.hstack([b8, gap, o8])).save(folder / f"{r['id']}_before_after.png")
        row = dict(id=r['id'], font=r['font'], psnr_blurred=psnr(b - psf_b_, s - psf_s), psnr_restored=psnr(p, s - psf_s_),
                   cer_restored=cer(o8, truth), cer_sharp_reference=cer(s8, truth),
                   crnn_acc=1 - lev_(norm_s(O.read(CRNN, np.clip(np.median(out[0, 0].cpu().numpy()) - out[0, 0].cpu().numpy(), 0, None))), norm_s(' '.join(x.strip() for x in truth.splitlines() if x.strip()))) / max(1, len(norm_s(' '.join(truth.split())))))
        res.append(row); log('EVAL', folder.name, row)
    def mean(k, rr): v = [x[k] for x in rr if x[k] is not None]; return float(np.mean(v)) if v else None
    summ = {k: mean(k, res) for k in ['psnr_blurred', 'psnr_restored', 'cer_restored', 'cer_sharp_reference', 'crnn_acc']}
    summ['per_font'] = {f: {k: mean(k, [x for x in res if x['font'] == f]) for k in ['psnr_restored', 'cer_restored', 'crnn_acc']} for f in ['Times', 'Verdana']}
    (folder / 'metrics.json').write_text(json.dumps(dict(count=len(res), mean=summ, metrics=res), indent=2))
    return summ
status(stage='evaluate_validation'); val_summary = evaluate(split['validation'], psf_s, psf_b, OUT / 'validation_outputs')
# External test uses its own PSF calibration images (mismatched calibration caused artifacts earlier).
ext = []
for font, tag in [('Times', 'timesR'), ('Verdana', 'verdanaRef')]:
    for p in sorted(TB.glob(f'*Step_{LEVEL}_*{tag}*sample_*.tif')):
        if p.name.startswith('._'): continue
        sp = TS / p.name
        ext.append(dict(id=f'{font.lower()}_{sample_no(p.name):04d}', font=font, sharp=sp, blurred=p, text=sp.with_suffix('.txt')))
assert len(ext) == 40, len(ext)
tps = TS / TPB.name; tpb = TPB
status(stage='evaluate_external_test')
test_summary = evaluate(ext, t(load(tps)).to(DEV), t(load(tpb)).to(DEV), OUT / 'test_outputs')
final = dict(level=LEVEL, finetune_selected_epoch=ck['epoch'],
             config=dict(FWD_EPOCHS=FWD_EPOCHS, PRETRAIN_SAMPLES=PRETRAIN_SAMPLES, FT_EPOCHS=FT_EPOCHS), geometry=GEOM,
             validation=val_summary, external_test_40=test_summary)
(OUT / 'RESULTS.json').write_text(json.dumps(final, indent=2)); status(stage='complete')
log('FINAL', json.dumps(final, indent=2))

# ---------------- compact reproduce bundle (no images) ----------------
BUNDLE = OUT / 'bundle'; BUNDLE.mkdir(exist_ok=True)
torch.save({'kernel': blur.conv2d.weight.detach().cpu()[0, 0].half(),
            'rd_params': blur.rd_params.detach().cpu(), 'rd_fac': float(blur.rd_fac)}, BUNDLE / 'forward.pt')
torch.save({'state': net.state_dict(), 'base': net.e1[0].out_channels, 'epoch': ck['epoch']}, BUNDLE / 'unet.pt')
hp = dict(level=LEVEL, seed=SEED, image_size=[H, W], kernel_size=K, forward=dict(kernel='closed-form least squares (Wiener, lam=1e-3*mean)', distortion_epochs=FWD_EPOCHS, distortion_lr=2e-6),
          unet=dict(init_from=os.environ.get('INIT_FROM'), base_features=net.e1[0].out_channels, loss='L1 + 0.1*MSE + %g*CTC(frozen CRNN)' % BETA, amp='fp16'),
          pretrain=dict(samples=PRETRAIN_SAMPLES, lr=1e-4, optimizer='AdamW', noise_variance=1e-3, synthetic_fonts={k: Path(v).name for k, v in FONT_FILES.items()}),
          finetune=dict(synthetic_rehearsal_prob=MIX, selection='real val + %g * digit-rich synthetic val' % SYN_W, epochs=FT_EPOCHS, lr=float(os.environ.get('FT_LR', 1e-4)), schedule='cosine', optimizer='AdamW', hflip=True, selected_epoch=ck['epoch']),
          split='89 train / 10 val / 1 internal test per font, seed 1234', preprocessing='uint16/256 -> uint8, subtract PSF calibration image (Times CAM01/CAM02)')
for name, obj in [('hyperparameters.json', hp), ('geometry_calibration.json', GEOM), ('results.json', final)]:
    (BUNDLE / name).write_text(json.dumps(obj, indent=2))
for f in ['split.json', 'forward_history.json', 'finetune_history.json']: (BUNDLE / f).write_bytes((OUT / f).read_bytes())
for f in ['validation_outputs', 'test_outputs']: (BUNDLE / f'{f}_metrics.json').write_bytes((OUT / f / 'metrics.json').read_bytes())
log('BUNDLE', {p.name: p.stat().st_size for p in BUNDLE.iterdir()})
