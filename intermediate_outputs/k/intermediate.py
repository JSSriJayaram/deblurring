# Meaningful-text experiment: render English text in the HDC layout, blur it with each level's fitted forward model
# (+ noise), deblur with that level's U-Net, read with our fine-tuned CRNN, and decode with / without a character
# language model (CTC prefix beam search + 6-gram LM, shallow fusion). Random-character lines rendered the same way
# are the control: an LM can only help when the text has structure.
import sys, glob, json, math, random, re, string, collections, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/ocr_lib.py').parent; sys.path.insert(0, str(PK)); import hdc_restore as R; import ocr_lib as O
DEV = torch.device('cuda'); OUT = Path('/kaggle/working'); T0 = time.time(); random.seed(0); np.random.seed(0); torch.manual_seed(0)
def log(*a): print(f'{time.time() - T0:7.0f}s', *a, flush=True)
H, W = 1460, 2360; CH = O.CHARS; CIDX = {c: i + 1 for i, c in enumerate(CH)}
# ---------- corpus: Project Gutenberg books via nltk (train LM on some books, test sentences from a held-out book) ----------
import subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nltk'], check=False)
import nltk; nltk.download('gutenberg', quiet=True); from nltk.corpus import gutenberg
books = gutenberg.fileids(); log('books', books)
TEST_BOOK = 'austen-emma.txt'; VAL_BOOK = 'austen-persuasion.txt'
def clean(t): return ' '.join(re.sub(r'[^A-Za-z0-9 ]', ' ', t).split())
lm_text = ' '.join(clean(gutenberg.raw(b)) for b in books if b not in (TEST_BOOK, VAL_BOOK))
# LM over the characters the OCR can emit (spaces are not emitted by the CRNN), sentence-level stream
LMS = ''.join(c for c in lm_text if c in CIDX)
N = 6
counts = [collections.defaultdict(collections.Counter) for _ in range(N)]
for i in range(len(LMS)):
    for k in range(N):
        if i - k < 0: break
        counts[k][LMS[i - k:i]][LMS[i]] += 1
log('LM chars', len(LMS))
V = len(CH); _cache = {}
def lm_lp(ctx, c):  # interpolated absolute-discount backoff
    key = (ctx[-(N - 1):], c)
    if key in _cache: return _cache[key]
    p = 1.0 / V; ctx = ctx[-(N - 1):]
    for k in range(0, N):
        if k > len(ctx): break
        h = ctx[len(ctx) - k:] if k else ''
        cnt = counts[k].get(h)
        if not cnt: continue
        tot = sum(cnt.values()); d = 0.75; nu = len(cnt)
        p = max(cnt.get(c, 0) - d, 0) / tot + d * nu / tot * p
    v = math.log(p); _cache[key] = v; return v
def make_lines(book, n_imgs, rng):
    words = clean(gutenberg.raw(book)).split(); out = []
    while len(out) < n_imgs:
        i = rng.randrange(len(words) - 40); lines = []; cur = ''
        for w in words[i:i + 40]:
            nxt = (cur + ' ' + w).strip()
            if len(nxt) <= 11: cur = nxt
            else:
                if 7 <= len(cur): lines.append(cur)
                cur = w if len(w) <= 11 else ''
            if len(lines) == 3: break
        if len(lines) == 3: out.append(lines)
    return out
def rand_lines(n_imgs, rng):
    pool = string.ascii_letters + string.digits
    return [[''.join(rng.choice(pool) for _ in range(10)) for _ in range(3)] for _ in range(n_imgs)]
# ---------- rendering (same geometry calibration as U-Net training) ----------
def find_font(names):
    for n in names:
        for root in ['/usr/share/fonts', '/usr/share/opentype', '/usr/local/lib/python3*/dist-packages/matplotlib/mpl-data/fonts', '/usr/lib/python3*/dist-packages/matplotlib/mpl-data/fonts']:
            hits = glob.glob(f'{root}/**/{n}', recursive=True)
            if hits: return Path(hits[0])
    raise FileNotFoundError(names)
FONT = {'Times': find_font(['LiberationSerif-Regular.ttf', 'NimbusRoman-Regular.otf', 'DejaVuSerif.ttf']), 'Verdana': find_font(['DejaVuSans.ttf', 'LiberationSans-Regular.ttf'])}
def render_line(text, font_file, size, xscale=1.0):
    f = ImageFont.truetype(str(font_file), size); l, tp, r, bt = f.getbbox(text)
    im = Image.new('L', (r - l + 8, bt - tp + 8), 0); ImageDraw.Draw(im).text((4 - l, 4 - tp), text, font=f, fill=255)
    if xscale != 1.0: im = im.resize((max(1, round(im.width * xscale)), im.height), Image.Resampling.BICUBIC)
    a = np.asarray(im, np.float32) / 255; ys, xs = np.where(a > 0.35)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
def make_sharp(lines, font, g, rng):
    canvas = np.zeros((H, W), np.float32)
    for cy, txt in zip(g['line_centres'], lines):
        a = render_line(txt, FONT[font], g['size'], g['xscale']); h, w = a.shape; w = min(w, W - 40)
        y = int(cy - h / 2 + rng.uniform(-10, 10)); x = int(g['cx'] - w / 2 + rng.uniform(-40, 40)); x = min(max(x, 0), W - w); y = min(max(y, 0), H - h)
        canvas[y:y + h, x:x + w] = np.maximum(canvas[y:y + h, x:x + w], a[:, :w])
    return torch.from_numpy(-g['ink'] * canvas)[None, None].to(DEV)
# ---------- decoding ----------
def lse(a, b):
    if a == -math.inf: return b
    if b == -math.inf: return a
    m = max(a, b); return m + math.log1p(math.exp(-abs(a - b)))
def beam_lm(lp, lam, bonus, B=16, topc=8, ctx0=''):
    beams = {'': (0.0, -math.inf, 0.0)}  # prefix -> (p_blank, p_nonblank, lm score)
    for t in range(lp.shape[0]):
        nb = {}; cs = np.argsort(lp[t])[-topc:]
        def add(pre, pb, pnb, lm):
            o = nb.get(pre, (-math.inf, -math.inf, lm)); nb[pre] = (lse(o[0], pb), lse(o[1], pnb), lm)
        for pre, (pb, pnb, lm) in beams.items():
            tot = lse(pb, pnb)
            for c in cs:
                p = float(lp[t, c])
                if c == 0: add(pre, tot + p, -math.inf, lm); continue
                ch = CH[c - 1]; npre = pre + ch
                if pre and pre[-1] == ch:
                    add(npre, -math.inf, pb + p, lm + lm_lp(ctx0 + pre, ch)); add(pre, -math.inf, pnb + p, lm)
                else: add(npre, -math.inf, tot + p, lm + lm_lp(ctx0 + pre, ch))
        beams = dict(sorted(nb.items(), key=lambda kv: -(lse(kv[1][0], kv[1][1]) + lam * kv[1][2] + bonus * len(kv[0])))[:B])
    return max(beams.items(), key=lambda kv: lse(kv[1][0], kv[1][1]) + lam * kv[1][2] + bonus * len(kv[0]))[0]
def norm(s): return ' '.join(s.split())
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def acc(pred, truth): t = truth.replace(' ', ''); return 1 - lev(pred.replace(' ', ''), t) / max(1, len(t))
crnn = O.load(PK / 'crnn_robust.pt', 'crnn', DEV); crnn.load_state_dict(torch.load(PK / 'crnn_l15_19.pt', map_location=DEV)); crnn.eval()
def line_lps(ink):
    crops = O.segment(ink); xs, ws = zip(*[O.to_tensor(O.norm_line(c)) for c in crops])
    with torch.no_grad(): lg = crnn(torch.stack(xs).to(DEV)).float().log_softmax(-1).cpu().numpy()
    return [lg[i, :max(1, math.ceil(ws[i] / 4))] for i in range(len(crops))]
def distort(blur, im):  # forward radial distortion (hdc_restore only ships undistort)
    b_, _, h, w = im.shape; v = (w - h) // 2
    p_ = F.pad(im, (0, 0, v, v), mode='reflect')
    o = F.grid_sample(p_, blur.grid(False).expand(b_, -1, -1, -1), mode='bilinear', padding_mode='reflection', align_corners=False)
    return o[..., v:w - v, :]

# ---------- intermediate outputs ----------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIG = OUT / 'figs'; FIG.mkdir(exist_ok=True); INFO = {}
crnn0 = O.load(PK / 'crnn_robust.pt', 'crnn', DEV)
def show(ax, a, t, cmap='gray', sym=False):
    a = np.asarray(a, np.float32)
    if sym: v = max(abs(np.percentile(a, 1)), abs(np.percentile(a, 99)), 1e-6); ax.imshow(a, cmap='RdBu_r', vmin=-v, vmax=v)
    else: ax.imshow(a, cmap=cmap, vmin=np.percentile(a, 0.5), vmax=np.percentile(a, 99.5))
    ax.set_title(t, fontsize=10); ax.axis('off')
def acts(net, x):
    st = {}
    hs = [getattr(net, n).register_forward_hook(lambda m, i, o, n=n: st.__setitem__(n, o.detach())) for n in ['e1', 'e2', 'e3', 'e4', 'br', 'd4', 'd3', 'd2', 'd1']]
    with torch.no_grad(): y = net(x).float()
    for h in hs: h.remove()
    return y, st
def act_fig(st, path, title):
    names = ['e1', 'e2', 'e3', 'e4', 'br', 'd4', 'd3', 'd2', 'd1']; labels = {'e1': 'encoder 1', 'e2': 'encoder 2', 'e3': 'encoder 3', 'e4': 'encoder 4', 'br': 'bottleneck', 'd4': 'decoder 4', 'd3': 'decoder 3', 'd2': 'decoder 2', 'd1': 'decoder 1'}
    fig, axs = plt.subplots(4, 9, figsize=(22, 7))
    for j, n in enumerate(names):
        a = st[n][0].float(); e = a.flatten(1).std(1); top = e.argsort(descending=True)[:4]
        for i, c in enumerate(top): show(axs[i, j], a[c].cpu().numpy(), f'{labels[n]} ch{int(c)} ({a.shape[0]}ch, {a.shape[1]}x{a.shape[2]})' if i == 0 else f'ch{int(c)}', cmap='magma')
    fig.suptitle(title + ' - 4 most active channels per U-Net stage', fontsize=14); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()
def ctc_fig(models, crops, truth_lines, path, title, lm=None):
    fig, axs = plt.subplots(len(crops), 1 + len(models), figsize=(6 + 7 * len(models), 2.6 * len(crops)), squeeze=False); out = {}
    for i, c in enumerate(crops):
        x, w = O.to_tensor(O.norm_line(c)); axs[i, 0].imshow(x[0, :, :w], cmap='gray_r'); axs[i, 0].set_title(f'line {i + 1} crop -> 64 px high (OCR input)\ntruth: {truth_lines[i] if i < len(truth_lines) else ""}', fontsize=10); axs[i, 0].axis('off')
        for j, (mn, m) in enumerate(models.items()):
            with torch.no_grad(): lg = m(x[None].to(DEV)).float().softmax(-1)[0, :max(1, math.ceil(w / 4))].cpu().numpy()
            g = O.decode(torch.from_numpy(np.log(lg + 1e-9))[None], [w])[0]; txt = f'greedy: {g}'
            if lm is not None and mn == list(models)[-1]: l2 = beam_lm(np.log(lg + 1e-9), *lm); txt += f'   |  + language model: {l2}'; out.setdefault('lm', []).append(l2)
            out.setdefault(mn, []).append(g)
            used = np.argsort(lg.max(0))[-14:]; ax = axs[i, 1 + j]
            ax.imshow(lg[:, used].T, aspect='auto', cmap='viridis', vmin=0, vmax=1); ax.set_yticks(range(len(used)), ['_' if k == 0 else CH[k - 1] for k in used], fontsize=7)
            ax.set_xlabel('time step (each = 4 pixel columns)', fontsize=8); ax.set_title(f'{mn}: CTC probabilities ("_" = blank)\n{txt}', fontsize=10)
    fig.suptitle(title, fontsize=13); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(); return out
rng = random.Random(7); eng = make_lines(TEST_BOOK, 3, rng)
MODELS = {'original CRNN': crnn0, 'fine-tuned CRNN (L15-19)': crnn}
for L in [15, 17, 19]:
    blur, net = R.load_bundle(PK / f'level_{L}', DEV); GEOM = json.loads((PK / f'level_{L}' / 'geometry_calibration.json').read_text()); lines = eng[0]; font = 'Times'
    with torch.no_grad():
        s = make_sharp(lines, font, GEOM[font], random.Random(5)); cv = blur.conv2d(s); ds = distort(blur, cv); b = ds * (1 + torch.randn_like(ds) * math.sqrt(1e-3)); u = blur.undistort(b)
    y, st = acts(net, u)
    k = blur.conv2d.weight[0, 0].detach().float().cpu().numpy(); c0 = k.shape[0] // 2; kc = k[c0 - 120:c0 + 121, c0 - 120:c0 + 121]
    fig, axs = plt.subplots(2, 4, figsize=(22, 8)); A = lambda t: t[0, 0].detach().float().cpu().numpy()
    show(axs[0, 0], A(s), '1. sharp text (rendered, ink < 0)', 'gray'); show(axs[0, 1], np.log(kc + 1e-7), f'2. fitted blur kernel L{L} (log, centre 241 px)', 'magma')
    show(axs[0, 2], A(cv), '3. after convolution with kernel', 'gray'); show(axs[0, 3], A(b), '4. + radial distortion + noise = blurred input', 'gray')
    show(axs[1, 0], A(u), '5. undistorted (U-Net input)', 'gray'); show(axs[1, 1], A(y), '6. U-Net output', 'gray')
    show(axs[1, 2], A(y) - A(s), f'7. error (output - sharp), PSNR {10 * np.log10(1 / float(((y - s) ** 2).mean())):.1f} dB', sym=True)
    ink = np.clip(-A(y), 0, None); show(axs[1, 3], ink, '8. ink map given to the OCR', 'gray_r')
    fig.suptitle(f'Level {L}, English text: synthesize -> blur -> deblur', fontsize=15); plt.tight_layout(); plt.savefig(FIG / f'L{L}_syn_1_pipeline.png', dpi=110); plt.close()
    act_fig(st, FIG / f'L{L}_syn_2_unet_activations.png', f'Level {L} English text')
    best = (0.3, 2.0) if L > 15 else (0.3, 1.0)
    INFO[f'L{L}_syn'] = dict(truth=lines, **ctc_fig(MODELS, O.segment(ink), lines, FIG / f'L{L}_syn_3_ocr_ctc.png', f'Level {L} English text: OCR reading, original vs fine-tuned (+ language model)', lm=best))
    # real official test image
    TPB = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); TB = TPB.parent; TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused'))
    p = sorted(x for x in TB.glob(f'*Step_{L}_*verdana*sample_*.tif') if not x.name.startswith('._'))[0]
    ps, pb = R.load(TS / TPB.name).to(DEV), R.load(TPB).to(DEV); bl = R.load(p).to(DEV); sh = R.load(TS / p.name).to(DEV)
    with torch.no_grad(): u = blur.undistort(bl - pb)
    y, st = acts(net, u); tl = [x.strip() for x in (TS / p.name).with_suffix('.txt').read_text(errors='ignore').splitlines() if x.strip()]
    fig, axs = plt.subplots(2, 4, figsize=(22, 8))
    show(axs[0, 0], A(bl), '1. official blurred photo', 'gray'); show(axs[0, 1], A(pb), '2. blurred PSF / empty-paper calibration photo', 'gray')
    show(axs[0, 2], A(bl - pb), '3. photo - calibration (paper ~0, ink < 0)', 'gray'); show(axs[0, 3], A(u), '4. undistorted (U-Net input)', 'gray')
    show(axs[1, 0], A(y), '5. U-Net output', 'gray'); show(axs[1, 1], A((y + ps).clamp(0, 1)), '6. + sharp calibration = final image', 'gray')
    show(axs[1, 2], A(sh), '7. ground-truth sharp photo', 'gray'); show(axs[1, 3], A(y) - A(sh - ps), f'8. error, PSNR {10 * np.log10(1 / float(((y - (sh - ps)) ** 2).mean())):.1f} dB', sym=True)
    fig.suptitle(f'Level {L}, official test image {p.name[-8:-4]} (Verdana)', fontsize=15); plt.tight_layout(); plt.savefig(FIG / f'L{L}_real_1_pipeline.png', dpi=110); plt.close()
    act_fig(st, FIG / f'L{L}_real_2_unet_activations.png', f'Level {L} official test image')
    img = (y + ps).clamp(0, 1); o_ = img[0, 0].cpu().numpy(); ink = np.clip(np.median(o_) - o_, 0, None)
    INFO[f'L{L}_real'] = dict(file=p.name, truth=tl, **ctc_fig(MODELS, O.segment(ink), tl, FIG / f'L{L}_real_3_ocr_ctc.png', f'Level {L} official test image: OCR reading, original vs fine-tuned CRNN'))
    log('LEVEL', L, json.dumps({k: v for k, v in INFO.items() if k.startswith(f'L{L}')}))
    del blur, net; torch.cuda.empty_cache()
(OUT / 'intermediate.json').write_text(json.dumps(INFO, indent=1)); log('DONE')
