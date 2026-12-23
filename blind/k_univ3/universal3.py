# Task 5: ONE universal blind deblurring model for documents (not tied to an HDC level).
# Train: synthetic document crops (Gutenberg text, many fonts/sizes/layouts, form lines, uneven lighting) blurred with
#        random defocus PSFs (disk radius 1.5-180 px, ellipticity, softening, sometimes real HDC kernels) + noise.
# Model: input = [blurred, Wiener deconvolution with the ESTIMATED disk, radius map] -> U-Net -> sharp (deep-Wiener style).
# Test (radius always estimated blindly from the image itself with blindpsf.py):
#   (a) synthetic pages with UNSEEN fonts (mono / italic / bold) and an UNSEEN book
#   (b) real scanned forms (FUNSD test set) blurred with defocus disks -> OCR (Tesseract) vs OCR of the clean scan
#   (c) real HDC level 15/16 test photos -> our CRNN OCR, compared with the level-specific U-Net results
import sys, os, glob, json, math, random, re, time, subprocess
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
T0 = time.time(); OUT = Path('/kaggle/working'); (OUT / 'figs').mkdir(exist_ok=True)
def log(*a): print(f'{time.time() - T0:7.0f}s', *a, flush=True)
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
SRC = Path(__file__).parent if '__file__' in globals() else Path('.')
sys.path.insert(0, '/kaggle/src'); sys.path.insert(0, str(one('/kaggle/input/**/blindpsf.py').parent))
import blindpsf as B
DEV = torch.device('cuda'); random.seed(0); np.random.seed(0); torch.manual_seed(0)
subprocess.run('apt-get -qq install -y tesseract-ocr > /dev/null 2>&1; pip -q install pytesseract nltk', shell=True)
try:
    import pytesseract; pytesseract.get_tesseract_version(); HAVE_TESS = True
except Exception as e: HAVE_TESS = False; log('no tesseract', e)
import nltk; nltk.download('gutenberg', quiet=True); from nltk.corpus import gutenberg
TEST_BOOK = 'melville-moby_dick.txt'
def clean(t): return ' '.join(re.sub(r'[^A-Za-z0-9 .,;:!?\'"()-]', ' ', t).split())
TRAIN_TXT = clean(' '.join(gutenberg.raw(b) for b in gutenberg.fileids() if b != TEST_BOOK)); TEST_TXT = clean(gutenberg.raw(TEST_BOOK))
fonts = sorted(set(glob.glob('/usr/share/fonts/**/*.ttf', recursive=True) + glob.glob('/usr/local/lib/python3*/dist-packages/matplotlib/mpl-data/fonts/ttf/*.ttf')))
fonts = [f for f in fonts if not any(x in Path(f).name for x in ['STIX', 'cmex', 'cmmi', 'cmsy', 'cmb', 'cmr', 'cmss', 'cmtt', 'Display'])]
TEST_FONTS = [f for f in fonts if any(x in Path(f).name for x in ['Mono', 'Italic', 'Oblique', 'Bold'])]
TRAIN_FONTS = [f for f in fonts if f not in TEST_FONTS]
log('train fonts', [Path(f).name for f in TRAIN_FONTS]); log('unseen test fonts', [Path(f).name for f in TEST_FONTS])
# ---------------- synthetic documents ----------------
FORMS = [np.asarray(Image.open(f).convert('L'), np.float32) / 255 for f in sorted(glob.glob('/kaggle/input/**/training_data/images/*.png', recursive=True))]
log('real scanned forms for training', len(FORMS)); ALNUM = [c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789']
def render_any(size, rng, text_src, font_list):
    """Training page and its letter size: real scanned form (30%), short random-character lines (25%) or book text."""
    H, W = size; u = rng.random()
    if FORMS and u < 0.3:
        a = FORMS[rng.integers(len(FORMS))]; z = rng.uniform(1.2, 3.0); im = Image.fromarray((a * 255).astype(np.uint8)); im = im.resize((int(a.shape[1] * z), int(a.shape[0] * z)), Image.BICUBIC)
        a = np.asarray(im, np.float32) / 255; a = np.pad(a, ((0, max(0, H - a.shape[0])), (0, max(0, W - a.shape[1]))), mode='reflect'); y0 = rng.integers(0, a.shape[0] - H + 1); x0 = rng.integers(0, a.shape[1] - W + 1)
        a = a[y0:y0 + H, x0:x0 + W]; return (rng.uniform(0, .2) + a * rng.uniform(.65, .8)).astype(np.float32), 16 * z
    if u < 0.55:
        fs = int(rng.uniform(28, 80)); font = ImageFont.truetype(rng.choice(font_list), fs); im = Image.new('L', (W, H), 255); d = ImageDraw.Draw(im); y = int(rng.integers(0, H // 3)); sp = rng.uniform(1.0, 1.7); x0 = int(rng.integers(20, W // 3))
        while y < H - fs: d.text((x0 + int(rng.integers(-fs, fs)), y), ''.join(rng.choice(ALNUM, int(rng.integers(6, 22)))), fill=0, font=font); y += int(fs * sp)
        a = np.asarray(im, np.float32) / 255; ink = rng.uniform(0, .3); a = ink + (rng.uniform(.65, .97) - ink) * a
        yy, xx = np.mgrid[:H, :W] / H; return np.clip(a * (1 - rng.uniform(0, .35) * ((xx - rng.uniform(.3, .7)) ** 2 + (yy - rng.uniform(.3, .7)) ** 2)), 0, 1).astype(np.float32), fs
    a, fs = render(size, rng, text_src, font_list, return_size=True); return a, fs
def render(size, rng, text_src, font_list, return_text=False, return_size=False, font_px=None):
    H, W = size; paper = rng.uniform(0.75, 0.97); ink = rng.uniform(0.0, 0.3)
    im = Image.new('L', (W, H), 255); d = ImageDraw.Draw(im)
    fs = font_px or int(np.exp(rng.uniform(np.log(16), np.log(72)))); font = ImageFont.truetype(rng.choice(font_list), fs)
    sp = rng.uniform(1.15, 1.9); y = rng.integers(-fs, fs); cols = 2 if rng.random() < 0.25 else 1
    colw = W // cols; lines = []
    for c in range(cols):
        y = rng.integers(-fs, fs); x0 = c * colw + rng.integers(4, 40)
        while y < H:
            i = rng.integers(0, len(text_src) - 400); words = text_src[i:i + 400].split(' ')[1:]; line = ''
            for w in words:
                if d.textlength(line + ' ' + w, font=font) > colw - 50: break
                line = (line + ' ' + w).strip()
            if rng.random() < 0.1: line = line[:rng.integers(3, max(4, len(line)))]
            d.text((x0, y), line, fill=0, font=font); lines.append(line); y += int(fs * sp)
    for _ in range(rng.integers(0, 4) if rng.random() < 0.4 else 0):  # form rules / boxes
        if rng.random() < 0.5: yy = rng.integers(0, H); d.line([(rng.integers(0, W // 2), yy), (rng.integers(W // 2, W), yy)], fill=0, width=int(rng.integers(1, 4)))
        else: x1, y1 = rng.integers(0, W // 2), rng.integers(0, H // 2); d.rectangle([x1, y1, x1 + rng.integers(60, W // 2), y1 + rng.integers(40, H // 2)], outline=0, width=int(rng.integers(1, 3)))
    a = np.asarray(im, np.float32) / 255; a = ink + (paper - ink) * a
    yy, xx = np.mgrid[:H, :W] / max(H, W); light = 1 + rng.uniform(-0.12, 0.12) * (xx - .5) + rng.uniform(-0.12, 0.12) * (yy - .5) - rng.uniform(0, 0.15) * ((xx - .5) ** 2 + (yy - .5) ** 2)
    a = np.clip(a * light, 0, 1).astype(np.float32)
    return (a, fs) if return_size else (a, ' '.join(lines)) if return_text else a
CAN, CROP = 1024, 768
class Docs(torch.utils.data.IterableDataset):
    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); rng = np.random.default_rng(1000 + (wi.id if wi else 0) + int(time.time()))
        while True:
            a, fs = render_any((CAN, CAN), rng, TRAIN_TXT, TRAIN_FONTS); yield torch.from_numpy(a), float(fs)
loader = iter(torch.utils.data.DataLoader(Docs(), batch_size=4, num_workers=4))
# ---------------- PSFs ----------------
REAL_K = []
for f in glob.glob('/kaggle/input/**/forward.pt', recursive=True):
    try:
        k = torch.load(f, map_location='cpu', weights_only=False)['kernel'].float(); k = k.clamp(min=0); k = k / k.sum()
        n = k.shape[-1]; yy, xx = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing='ij')
        cy, cx = float((k * yy).sum()), float((k * xx).sum()); rad = float(torch.sqrt(2 * (k * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum()))
        if rad <= 100: REAL_K.append(k)
    except Exception: pass
log('real HDC kernels available', len(REAL_K))
def disk_kernel(r, ell=1.0, ang=0.0, soft=0.0, size=None):
    n = size or (2 * int(math.ceil(r * 1.15 + 3 * soft + 2)) + 1); c = n // 2; ss = 4
    g = (torch.arange(n * ss, dtype=torch.float32) + 0.5) / ss - n / 2; yy, xx = torch.meshgrid(g, g, indexing='ij')  # centred on the middle pixel
    ca, sa = math.cos(ang), math.sin(ang); u = (xx * ca + yy * sa) / ell; v = (-xx * sa + yy * ca) * ell
    k = ((u ** 2 + v ** 2) <= r ** 2).float(); k = F.avg_pool2d(k[None, None], ss)[0, 0]
    if soft > 0.3:
        t = torch.arange(-int(3 * soft), int(3 * soft) + 1, dtype=torch.float32); gk = torch.exp(-t ** 2 / (2 * soft ** 2)); gk /= gk.sum()
        k = F.conv2d(F.conv2d(k[None, None], gk.view(1, 1, 1, -1), padding=(0, len(t) // 2)), gk.view(1, 1, -1, 1), padding=(len(t) // 2, 0))[0, 0]
    return k / k.sum()
def fft_conv(x, k):  # x: B,1,H,W ; k: kh,kw (odd) ; reflect padding, same size
    p = k.shape[-1] // 2; xp = F.pad(x, (p, p, p, p), mode='reflect'); H, W = xp.shape[-2:]
    y = torch.fft.irfft2(torch.fft.rfft2(xp) * torch.fft.rfft2(k.to(x.device), s=(H, W)), s=(H, W))
    return y[..., 2 * p:2 * p + x.shape[-2], 2 * p:2 * p + x.shape[-1]]
def wiener(y, r, nsr=1e-2):
    k = disk_kernel(max(r, 0.5)).to(y.device); p = k.shape[-1] // 2 + 8
    yp = F.pad(y, (p, p, p, p), mode='reflect'); H, W = yp.shape[-2:]
    kp = torch.zeros(H, W, device=y.device); kp[:k.shape[0], :k.shape[1]] = k; kp = torch.roll(kp, (-(k.shape[0] // 2), -(k.shape[1] // 2)), (0, 1))
    K = torch.fft.rfft2(kp); X = torch.fft.rfft2(yp) * torch.conj(K) / (K.abs() ** 2 + nsr)
    return torch.fft.irfft2(X, s=(H, W))[..., p:-p, p:-p]
def degrade(x, rng, fs):
    r = max(0.7, fs * float(np.exp(rng.uniform(np.log(0.03), np.log(0.6)))))  # blur relative to letter size (HDC level 15 is ~0.5)
    if False:
        k0 = REAL_K[rng.integers(len(REAL_K))]; s = rng.uniform(0.8, 1.2); n = int(k0.shape[-1] * s) | 1
        k = F.interpolate(k0[None, None], size=(n, n), mode='bilinear', align_corners=False)[0, 0].clamp(min=0); k = k / k.sum()
        yy, xx = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing='ij'); rr = torch.sqrt((yy.float() ** 2 + xx.float() ** 2))
        r = float(B.disk_radius_of(k.numpy())) if hasattr(B, 'disk_radius_of') else float(torch.sqrt((k * rr ** 2).sum() * 2))
    else:
        k = disk_kernel(r, ell=rng.uniform(0.92, 1.08), ang=rng.uniform(0, math.pi), soft=rng.uniform(0, 0.12) * r)
    y = fft_conv(x, k); gain = rng.uniform(0.85, 1.1); y = y * gain + rng.uniform(-0.03, 0.03)
    y = y + torch.randn_like(y) * rng.uniform(0.002, 0.02)
    return y, x * gain, r
# ---------------- model ----------------
class CB(nn.Sequential):
    def __init__(s, a, b): super().__init__(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.LeakyReLU(0.1, True), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.LeakyReLU(0.1, True))
class UNet(nn.Module):
    def __init__(s, cin=4, b=32):
        super().__init__(); ch = [b, 2 * b, 4 * b, 8 * b, 8 * b, 8 * b]
        s.enc = nn.ModuleList([CB(cin if i == 0 else ch[i - 1], ch[i]) for i in range(6)])
        s.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(5)])
        s.dec = nn.ModuleList([CB(2 * ch[i], ch[i]) for i in range(5)]); s.o = nn.Conv2d(b, 1, 1)
    def forward(s, x):
        H, W = x.shape[-2:]; m = 32; x = F.pad(x, (0, (-W) % m, 0, (-H) % m), mode='reflect'); f = []
        for i, e in enumerate(s.enc): x = e(x if i == 0 else F.max_pool2d(x, 2)); f.append(x)
        for i in reversed(range(5)): x = s.dec[i](torch.cat([s.up[i](x), f[i]], 1))
        return s.o(x)[..., :H, :W]
def net_input(y, r_hat):
    med = y.flatten(1).median(1).values.view(-1, 1, 1, 1); yc = y - med
    w1 = wiener(yc, r_hat, 1e-2).clamp(-1.5, 1.5); w2 = wiener(yc, r_hat, 1e-3).clamp(-1.5, 1.5)
    rm = torch.full_like(y, math.log(max(r_hat, 1)) / math.log(180))
    return torch.cat([yc, w1, w2, rm], 1), med
net = UNet().to(DEV)
_w = glob.glob('/kaggle/input/**/universal_v2.pt', recursive=True)
if _w: net.load_state_dict(torch.load(_w[0], map_location='cpu')); log('initialised from version 1 weights', _w[0])
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
ITERS = int(os.environ.get('ITERS', 40000)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=ITERS, pct_start=0.05)
scaler = torch.cuda.amp.GradScaler()
# fixed validation set (train fonts, train text)
vrng = np.random.default_rng(7); VAL = []
for i in range(48):
    a_, fs_ = render_any((CAN, CAN), vrng, TRAIN_TXT, TRAIN_FONTS); x = torch.from_numpy(a_)[None, None].to(DEV); y, xg, r = degrade(x, vrng, fs_)
    c = (CAN - CROP) // 2; VAL.append((y, xg[..., c:c + CROP, c:c + CROP], r))
def val_psnr():
    net.eval(); ps = []
    with torch.no_grad():
        for y, xg, r in VAL:
            inp, med = net_input(y, r); out = net(inp) + med; c = (CAN - CROP) // 2
            ps.append(float(10 * torch.log10(1 / ((out[..., c:c + CROP, c:c + CROP] - xg) ** 2).mean())))
    net.train(); return float(np.mean(ps))
TIME_LIMIT = 8.5 * 3600; best = -1; rng = np.random.default_rng(3); it = 0; hist = []
while it < ITERS and time.time() - T0 < TIME_LIMIT:
    x, fsb = next(loader); x = x[:, None].to(DEV); ys, xs, rs = [], [], []
    for j in range(x.shape[0]):
        y, xg, r = degrade(x[j:j + 1], rng, float(fsb[j])); r_hat = r * float(np.exp(rng.uniform(np.log(0.65), np.log(1.6))))  # simulate blind-estimate error
        inp, med = net_input(y, r_hat); c = (CAN - CROP) // 2 + rng.integers(-60, 61)
        ys.append(inp[..., c:c + CROP, c:c + CROP]); xs.append((xg - med)[..., c:c + CROP, c:c + CROP])
    inp = torch.cat(ys); tgt = torch.cat(xs)
    with torch.autocast('cuda', dtype=torch.float16): out = net(inp)
    loss = F.l1_loss(out.float(), tgt); opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); it += 1
    if it % 500 == 0: log('it', it, 'loss %.4f' % loss.item())
    if it % 2000 == 0 or it == ITERS:
        v = val_psnr(); hist.append(dict(it=it, val_psnr=v)); log('VAL', it, v)
        if v > best: best = v; torch.save(net.state_dict(), OUT / 'universal_unet.pt')
log('training done, iters', it, 'best val', best)
net.load_state_dict(torch.load(OUT / 'universal_unet.pt')); net.eval()
# ---------------- blind radius estimator prior (from sharp TRAINING pages) ----------------
prng = np.random.default_rng(11); PR = [render((1024, 1024), prng, TRAIN_TXT, TRAIN_FONTS).astype(np.float64) for _ in range(12)]
pf, pP = B.sharp_prior(PR)
def blind_r(y): return float(B.estimate_radius(y[0, 0].float().cpu().numpy().astype(np.float64), pf, pP, rmin=1, rmax=200, fmax=0.45)[0])
@torch.no_grad()
def restore(y, r):
    inp, med = net_input(y, r); return (net(inp) + med).clamp(0, 1)
def psnr(a, b): return float(10 * torch.log10(1 / ((a - b) ** 2).mean()))
def cer(a, b):
    a, b = ' '.join(a.split()), ' '.join(b.split())
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y_ in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y_))
        d = q
    return d[-1] / max(1, len(b))
def tess(img):
    if not HAVE_TESS: return ''
    a = (img[0, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8); return pytesseract.image_to_string(Image.fromarray(a), config='--psm 6')
RES = dict(train_iters=it, best_val=best, hist=hist)
trng = np.random.default_rng(99); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def evaluate(name, pages, radii):
    rows = []
    for n, (x, ref, pid) in enumerate(pages):
        x = x.to(DEV)
        for r in radii:
            y = fft_conv(x, disk_kernel(r)) + torch.randn_like(x) * 0.01; rh = blind_r(y); o = restore(y, rh); w = (wiener(y - y.median(), rh, 1e-3) + y.median()).clamp(0, 1)
            rows.append(dict(id=pid, r=r, r_hat=rh, psnr_blur=psnr(y.clamp(0, 1), x), psnr_wiener=psnr(w, x), psnr_net=psnr(o, x), cer_blur=min(1, cer(tess(y.clamp(0, 1)), ref)), cer_wiener=min(1, cer(tess(w), ref)), cer_net=min(1, cer(tess(o), ref)), cer_net_true_r=min(1, cer(tess(restore(y, r)), ref))))
            if n < 2:
                fig, ax = plt.subplots(1, 3, figsize=(21, 6.5)); sl = (slice(150, 650), slice(100, 800))
                for a_, im_, t_ in zip(ax, (x, y, o), ('original', f'blurred, true r = {r} px', f'our output, blind r = {rh:.1f} px')): a_.imshow(im_[0, 0].cpu().numpy()[sl], cmap='gray', vmin=0, vmax=1); a_.set_title(t_, fontsize=16); a_.axis('off')
                plt.tight_layout(); plt.savefig(OUT / 'figs' / f'{name}_{n}_r{r}.png', dpi=70); plt.close()
    for r in radii: g = [q for q in rows if q['r'] == r]; log(name, r, {k: round(float(np.mean([q[k] for q in g])), 3) for k in g[0] if k not in ('id', 'r')})
    RES[name] = rows; json.dump(RES, open(OUT / 'universal.json', 'w'), indent=1)
def real(fs, n):
    out = []
    for f in fs:
        im = Image.open(f).convert('L'); z = 2 if max(im.size) < 1500 else 1; im = im.resize((im.width * z, im.height * z), Image.BICUBIC); im.thumbnail((2000, 2000)); x = torch.from_numpy(np.asarray(im, np.float32) / 255)[None, None].clamp(0, 1) * .85 + .05; ref = tess(x)
        if len(ref.split()) > 30: out.append((x, ref, Path(f).name))
        if len(out) == n: break
    return out
pg = []
for k in range(15): a, t = render((1024, 1024), trng, TEST_TXT, TEST_FONTS, return_text=True, font_px=40); x = torch.from_numpy(a)[None, None]; pg.append((x, tess(x), str(k)))
evaluate('unseen_fonts', pg, [2, 4, 8, 12, 16])
evaluate('funsd_test', real(sorted(glob.glob('/kaggle/input/**/testing_data/images/*.png', recursive=True)), 25), [2, 4, 6, 8, 12])
inv = sorted(f for e in ('jpg', 'png', 'jpeg') for f in glob.glob('/kaggle/input/**/*.' + e, recursive=True) if 'funsd' not in f.lower() and 'noisy' not in f.lower())
log('invoice images', len(inv)); evaluate('invoices', real(inv, 20), [2, 4, 6, 8, 12]) if inv else None
json.dump(RES, open(OUT / 'universal.json', 'w'), indent=1); log('DONE')
