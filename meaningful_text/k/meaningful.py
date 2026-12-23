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
# ---------- run ----------
NIMG = 40; rng = random.Random(1)
sets = {'meaningful_val': make_lines(VAL_BOOK, 24, rng), 'meaningful_test': make_lines(TEST_BOOK, NIMG, rng), 'random_test': rand_lines(NIMG, rng)}
log('example meaningful', sets['meaningful_test'][:2], 'random', sets['random_test'][:1])
LAMS = [0.0, 0.3, 0.6, 1.0, 1.5]; BONUS = [0.0, 1.0, 2.0]
results = {}; examples = {}
for L in [15, 16, 17, 18, 19]:
    blur, net = R.load_bundle(PK / f'level_{L}', DEV); GEOM = json.loads((PK / f'level_{L}' / 'geometry_calibration.json').read_text())
    data = {}
    for sname, imgs in sets.items():
        rows = []
        for i, lines in enumerate(imgs):
            font = 'Times' if i % 2 == 0 else 'Verdana'; g = GEOM[font]; srng = random.Random(1000 * L + i)
            with torch.no_grad():
                s = make_sharp(lines, font, g, srng); b = distort(blur, blur.conv2d(s)); b = b * (1 + torch.randn_like(b) * math.sqrt(1e-3))
                p = net(blur.undistort(b)).float()
            ink = np.clip(-p[0, 0].cpu().numpy(), 0, None); lps = line_lps(ink)
            rows.append(dict(font=font, truth=' '.join(lines), lps=lps, psnr=float(10 * np.log10(1 / max(float(((p - s) ** 2).mean()), 1e-12)))))
            if i < 2 and L in (17, 19):
                v = lambda x: (np.clip(1 + x[0, 0].cpu().numpy() * 0.9, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(np.hstack([v(s), v(b), v(p)])[::3, ::3]).save(OUT / f'L{L}_{sname}_{i}.png')
        data[sname] = rows
    def score(rows, lam, bonus):
        a = []
        for r in rows:
            if lam == 0 and bonus == 0: pred = ''.join(O.decode(torch.from_numpy(lp)[None], [4 * lp.shape[0]])[0] for lp in r['lps'])
            else: pred = ''.join(beam_lm(lp, lam, bonus) for lp in r['lps'])
            a.append(acc(pred, r['truth']))
        return float(np.mean(a))
    grid = {(lam, bo): score(data['meaningful_val'], lam, bo) for lam in LAMS for bo in BONUS if lam > 0 or bo == 0}
    best = max(grid, key=grid.get)
    res = dict(psnr={k: float(np.mean([r['psnr'] for r in v])) for k, v in data.items()}, val_grid={f'{k[0]}/{k[1]}': v for k, v in grid.items()}, chosen=best)
    for sname in ['meaningful_test', 'random_test']:
        res[sname] = dict(greedy=score(data[sname], 0, 0), lm=score(data[sname], *best))
    ex = []
    for r in data['meaningful_test'][:4]:
        ex.append(dict(truth=r['truth'], greedy=' '.join(O.decode(torch.from_numpy(lp)[None], [4 * lp.shape[0]])[0] for lp in r['lps']), lm=' '.join(beam_lm(lp, *best) for lp in r['lps'])))
    results[L] = res; examples[L] = ex; log('LEVEL', L, json.dumps(res)); log('EXAMPLES', json.dumps(ex))
    (OUT / 'meaningful.json').write_text(json.dumps(dict(results=results, examples=examples), indent=1, default=str))
    del blur, net; torch.cuda.empty_cache()
log('DONE')
