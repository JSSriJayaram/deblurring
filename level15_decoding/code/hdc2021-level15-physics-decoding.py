# Level-15 test (40 images): better text reading of the U-Net output.
# Methods compared (character accuracy = 1 - CER on the whole 3-line text):
#   greedy_crnn / greedy_mamba : current OCR (argmax CTC)
#   beam_crnn                  : CTC prefix beam search, top-1
#   physics_rerank             : beam candidates (CRNN + Mamba) re-ranked by how well render->blur(our kernel)
#                                explains the REAL blurred photo (analysis-by-synthesis)
#   physics_local              : physics_rerank + greedy local search (confusable substitutions / deletions)
import sys, glob, json, os, re, time, math
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
L = int(os.environ.get('LEVEL', 15))
P = Path(sorted(glob.glob('/kaggle/input/**/ocr_lib.py', recursive=True), key=len)[0]).parent
sys.path.insert(0, str(P)); import hdc_restore as R; import ocr_lib as O
DEV = torch.device('cuda'); OUT = Path(f'/kaggle/working/decode2_level{L}'); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / 'log.txt', 'w'); T0 = time.time()
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
def find_font(names):
    for n in names:
        for root in ['/usr/share/fonts', '/usr/share/opentype', '/usr/local/lib/python3*/dist-packages/matplotlib/mpl-data/fonts', '/usr/lib/python3*/dist-packages/matplotlib/mpl-data/fonts']:
            hits = glob.glob(f'{root}/**/{n}', recursive=True)
            if hits: return Path(hits[0])
    raise FileNotFoundError(names)
FONT = {'Times': find_font(['LiberationSerif-Regular.ttf', 'NimbusRoman-Regular.otf', 'DejaVuSerif.ttf']),
        'Verdana': find_font(['DejaVuSans.ttf', 'LiberationSans-Regular.ttf', 'NimbusSans-Regular.otf'])}
DB = one(f'/kaggle/input/**/level_{L}/denoiser_ema.pt').parent; BUN = P; blur, net = R.load_bundle(DB, DEV); GEOM = json.loads((BUN / 'geometry_calibration.json').read_text())
OCR = {k: O.load(P / f'{k}_robust.pt', k, DEV) for k in ('crnn', 'mamba')}; CH = O.CHARS
log('fonts', FONT, 'chars', len(CH))
# ---------- data: validation (training-set photos, tune weight) + official test ----------
import re
TPB = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); TB = TPB.parent
TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused'))
CAL = {'test': (R.load(TS / TPB.name).to(DEV), R.load(TPB).to(DEV))}
rows = []
for font, tag in [('Times', 'timesR'), ('Verdana', 'verdanaRef')]:
    for p in sorted(TB.glob(f'*Step_{L}_*{tag}*sample_*.tif')):
        if not p.name.startswith('._'): rows.append(dict(set='test', font=font, blurred=p, sharp=TS / p.name, id=f"{font.lower()}_{p.stem[-4:]}"))
assert len(rows) == 40, len(rows)
ROOT = one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[1]
CAL['val'] = (R.load(one(str(ROOT / 'Times' / 'CAM01' / '*_PSF.tif'))).to(DEV), R.load(one(str(ROOT / 'Times' / 'CAM02' / '*_PSF.tif'))).to(DEV))
VAL = set(json.loads((P / 'split.json').read_text())['validation']); vrows = []
for font in ['Times', 'Verdana']:
    for p in sorted((ROOT / font / 'CAM01').glob('*sample_*.tif')):
        num = int(re.search(r'sample_(\d+)', p.name).group(1)); rid = f"{font.lower()}_{num:04d}"
        if not p.name.startswith('._') and rid in VAL: vrows.append(dict(set='val', font=font, sharp=p, blurred=ROOT / font / 'CAM02' / p.name, id=rid))
log('val images', len(vrows), 'test images', len(rows))
H, W = 1460, 2360
# ---------- helpers ----------
def norm(s): return ' '.join(s.split())
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def cer(pred, truth): t = norm(truth); return lev(norm(pred), t) / max(1, len(t))
def lse(a, b):
    if a == -math.inf: return b
    if b == -math.inf: return a
    m = max(a, b); return m + math.log(math.exp(a - m) + math.exp(b - m))
def beam(lp, B=32, topc=10):
    """CTC prefix beam search. lp: T x C log-probs (blank = 0). Returns [(text, logp)] best first."""
    beams = {(): (0.0, -math.inf)}
    for t in range(lp.shape[0]):
        nb = defaultdict(lambda: [-math.inf, -math.inf]); cs = np.argsort(lp[t])[-topc:]
        for pre, (pb, pnb) in beams.items():
            tot = lse(pb, pnb)
            for c in cs:
                p = float(lp[t, c])
                if c == 0: n = nb[pre]; n[0] = lse(n[0], tot + p); continue
                npre = pre + (int(c),); n = nb[npre]
                if pre and pre[-1] == c:
                    n[1] = lse(n[1], pb + p); m = nb[pre]; m[1] = lse(m[1], pnb + p)
                else: n[1] = lse(n[1], tot + p)
        beams = dict(sorted(((k, tuple(v)) for k, v in nb.items()), key=lambda kv: -lse(*kv[1]))[:B])
    return [(''.join(CH[i - 1] for i in k), lse(*v)) for k, v in sorted(beams.items(), key=lambda kv: -lse(*kv[1]))]
@torch.no_grad()
def line_logprobs(model, crops):
    xs, ws = zip(*[O.to_tensor(O.norm_line(c)) for c in crops])
    lg = model(torch.stack(xs).to(DEV)).float().log_softmax(-1).cpu().numpy()
    return [l[:max(1, int(math.ceil(w / 4)))] for l, w in zip(lg, ws)]
def render_line(text, font, size, xscale):
    f = ImageFont.truetype(str(FONT[font]), size); l, tp, r, bt = f.getbbox(text)
    im = Image.new('L', (r - l + 8, bt - tp + 8), 0); ImageDraw.Draw(im).text((4 - l, 4 - tp), text, font=f, fill=255)
    if xscale != 1.0: im = im.resize((max(1, round(im.width * xscale)), im.height), Image.Resampling.BICUBIC)
    a = np.asarray(im, np.float32) / 255; ys, xs = np.where(a > 0.35)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else np.zeros((4, 4), np.float32)
CONVC = {}
@torch.no_grad()
def conv_line(text, font, cy, cx):
    key = (text, font, round(cy), round(cx))
    if key in CONVC: return CONVC[key]
    g = GEOM[font]; a = render_line(text, font, g['size'], g['xscale']) if text else np.zeros((4, 4), np.float32); h, w = a.shape
    c = np.zeros((H, W), np.float32); y0 = int(round(cy - h / 2)); x0 = int(round(cx - w / 2))
    ys, xs = max(0, -y0), max(0, -x0); y0c, x0c = max(0, y0), max(0, x0)
    hh, ww = min(h - ys, H - y0c), min(w - xs, W - x0c); c[y0c:y0c + hh, x0c:x0c + ww] = a[ys:ys + hh, xs:xs + ww]
    r = R_conv(torch.from_numpy(c).to(DEV));
    if len(CONVC) > 120: CONVC.clear()
    CONVC[key] = r; return r
def R_conv(c): return blur.conv2d(-c[None, None])[0, 0]
def line_bands(ink, n=3):
    m = ink > max(0.15, 0.35 * float(np.percentile(ink, 99.9))); r = np.where(m.sum(1) > 15)[0]
    if len(r) == 0: return []
    gs = [g for g in np.split(r, np.where(np.diff(r) > 8)[0] + 1) if g[-1] - g[0] >= 12]
    out = []
    for g in gs:
        cols = np.where(m[g[0]:g[-1] + 1].sum(0) > 1)[0]; out.append(((g[0] + g[-1]) / 2, (cols[0] + cols[-1]) / 2))
    return out
@torch.no_grad()
def score(Y, other, cand, y0, y1, near=None):
    """min SSE over shifts of cand with closed-form ink scale/offset; coarse grid then fine. near = previous best shift."""
    yv = Y[y0:y1]; ym = yv - yv.mean(); oth = other[y0 - 0:y1] if other is not None else 0
    def sse(dy, dx):
        p = oth + torch.roll(cand, (dy, dx), (0, 1))[y0:y1]; pm = p - p.mean()
        a = (pm * ym).sum() / (pm * pm).sum().clamp(min=1e-12); return ((ym - a * pm) ** 2).sum()
    if near is None: grid = [(dy, dx) for dy in range(-8, 9, 4) for dx in range(-48, 49, 4)]
    else: grid = [(near[0] + dy, near[1] + dx) for dy in (-4, 0, 4) for dx in range(-12, 13, 4)]
    v = torch.stack([sse(*g) for g in grid]); by, bx = grid[int(v.argmin())]
    fine = [(by + dy, bx + dx) for dy in range(-3, 4) for dx in range(-3, 4)]
    v = torch.stack([sse(*g) for g in fine]); i = int(v.argmin())
    return float(v[i]) / float((ym ** 2).sum()), fine[i]
# confusable characters after blur (nearest blurred glyphs), per font
CONF = {}
for font in ['Times', 'Verdana']:
    G = torch.stack([conv_line(c, font, H / 2, W / 2)[H // 2 - 400:H // 2 + 400, W // 2 - 500:W // 2 + 500] for c in CH])
    d = torch.cdist(G.flatten(1), G.flatten(1)); d.fill_diagonal_(float('inf'))
    CONF[font] = {c: [CH[j] for j in d[i].argsort()[:4].tolist()] for i, c in enumerate(CH)}
    del G, d; torch.cuda.empty_cache()
CONVC.clear(); log('confusables ready', time.time() - T0)

# ---------- conditional residual diffusion (same code as training) ----------
import torch.nn as nn, torch.nn.functional as F
from scipy import ndimage
TSTEPS, RSCALE = 1000, 0.25
class TEmb(nn.Module):
    def __init__(s, d):
        super().__init__(); s.d = d; s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, 4 * d))
    def forward(s, t):
        h = s.d // 2; f = torch.exp(-math.log(10000) * torch.arange(h, device=t.device) / h)
        e = t.float()[:, None] * f[None]; return s.mlp(torch.cat([e.sin(), e.cos()], 1))
class RB(nn.Module):
    def __init__(s, a, b, td):
        super().__init__(); s.c1 = nn.Conv2d(a, b, 3, padding=1); s.n1 = nn.GroupNorm(8, b); s.c2 = nn.Conv2d(b, b, 3, padding=1); s.n2 = nn.GroupNorm(8, b)
        s.t = nn.Linear(td, b); s.sk = nn.Conv2d(a, b, 1) if a != b else nn.Identity()
    def forward(s, x, te):
        h = F.silu(s.n1(s.c1(x))) + s.t(te)[:, :, None, None]; h = F.silu(s.n2(s.c2(h))); return h + s.sk(x)
class Den(nn.Module):
    def __init__(s, c=48):
        super().__init__(); td = 4 * c; s.te = TEmb(c); ch = [c, 2 * c, 4 * c, 4 * c]
        s.inp = nn.Conv2d(3, c, 3, padding=1)
        s.down = nn.ModuleList([RB(ch[max(i - 1, 0)], ch[i], td) for i in range(4)])
        s.mid = RB(ch[3], ch[3], td)
        s.up = nn.ModuleList([RB(ch[i] + ch[i], ch[max(i - 1, 0)], td) for i in reversed(range(4))])
        s.out = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, xt, U, u, t):
        te = s.te(t); h = s.inp(torch.cat([xt, U * 4, u * 4], 1)); skips = []
        for i, blk in enumerate(s.down):
            h = blk(h, te); skips.append(h)
            if i < 3: h = F.avg_pool2d(h, 2)
        h = s.mid(h, te)
        for j, blk in enumerate(s.up):
            sk = skips[3 - j]
            if h.shape[-2:] != sk.shape[-2:]: h = F.interpolate(h, size=sk.shape[-2:], mode='nearest')
            h = blk(torch.cat([h, sk], 1), te)
        return s.out(h)
ema = Den().to(DEV); ema.load_state_dict(torch.load(DB / 'denoiser_ema.pt', map_location='cpu')); ema.eval()
DCH = json.loads((DB / 'diffusion_config.json').read_text())['choice']
TILE, STRIDE = 384, 320
def tiles(n, size):
    p = list(range(0, n - size + 1, STRIDE)); p += [n - size] if p[-1] != n - size else []; return p
WIN = torch.from_numpy(np.outer(np.hanning(TILE + 2)[1:-1], np.hanning(TILE + 2)[1:-1]).astype(np.float32) + 1e-3)[None, None].to(DEV)
@torch.no_grad()
def diff_residual(U, u, seeds=4):
    outs = []
    for sd in range(seeds):
        g = torch.Generator(device=DEV).manual_seed(sd); x = torch.randn(U.shape, device=DEV, generator=g)
        acc = torch.zeros_like(x); ws = torch.zeros_like(x)
        for y in tiles(H, TILE):
            for xx in tiles(W, TILE):
                sl = (..., slice(y, y + TILE), slice(xx, xx + TILE))
                with torch.autocast('cuda', dtype=torch.float16): p = ema(x[sl], U[sl], u[sl], torch.full((1,), TSTEPS - 1, device=DEV)).float()
                acc[sl] += p * WIN; ws[sl] += WIN
        outs.append(acc / ws)
    return torch.stack(outs).mean(0)
def medbg(a):
    sm = ndimage.median_filter(a[::4, ::4], size=15); return np.kron(sm, np.ones((4, 4), np.float32))[:a.shape[0], :a.shape[1]].astype(np.float32)
BG = {k: torch.from_numpy(medbg(v[0][0, 0].cpu().numpy()))[None, None].to(DEV) for k, v in CAL.items()}
@torch.no_grad()
def ctc_lp(model, crops, texts_per_line):
    """exact CTC log p(text | line) for every candidate text of every line."""
    xs, ws = zip(*[O.to_tensor(O.norm_line(c)) for c in crops])
    lg = model(torch.stack(xs).to(DEV)).float().log_softmax(-1)  # B,T,C
    idx = {c: i + 1 for i, c in enumerate(CH)}; out = []
    for i, texts in enumerate(texts_per_line):
        Tn = max(1, int(math.ceil(ws[i] / 4))); lp = lg[i:i + 1, :Tn].transpose(0, 1)  # T,1,C
        vals = []
        for t in texts:
            tg = torch.tensor([[idx[c] for c in t if c in idx] or [1]], device=DEV)
            v = float(F.ctc_loss(lp, tg, torch.tensor([Tn]), torch.tensor([tg.shape[1]]), reduction='sum')); vals.append(-v if math.isfinite(v) else -1e4)
        out.append(vals)
    return out
def ink_of(img): o = img[0, 0].cpu().numpy(); return np.clip(np.median(o) - o, 0, None)

# ---------- per image: restore (U-Net, U-Net+diffusion), candidates, features ----------
feats = []
for k, r in enumerate(vrows + rows):
    font = r['font']; PSr, PBr = CAL[r['set']]; bgS = BG[r['set']]
    truth_lines = [x.strip() for x in r['sharp'].with_suffix('.txt').read_text(errors='ignore').splitlines() if x.strip()]
    b = R.load(r['blurred']).to(DEV)
    with torch.no_grad():
        u = blur.undistort(b - PBr); p = net(u).float(); Y = u[0, 0]
        U = p + PSr - bgS; unet_img = (p + PSr).clamp(0, 1)
        st = DCH[font]['strength']; diff_img = (U + bgS + st * RSCALE * diff_residual(U, u)).clamp(0, 1)
    ink_u, ink_d = ink_of(unet_img), ink_of(diff_img); crops_u, crops_d = O.segment(ink_u), O.segment(ink_d)
    n = len(crops_d)
    greedy = {}
    for src, crops in [('unet', crops_u), ('diff', crops_d)]:
        for m, mod in OCR.items():
            lps = line_logprobs(mod, crops); greedy[f'{m}_{src}'] = [O.decode(torch.from_numpy(l)[None], [4 * l.shape[0]])[0] for l in lps]
            greedy[f'beams_{m}_{src}'] = [beam(l) for l in lps]
    pool = []
    for i in range(n):
        c = set()
        for key in [x for x in greedy if x.startswith('beams_')]: c |= {t for t, _ in greedy[key][i][:20] if t}
        c |= {greedy[f'{m}_{s}'][i] for m in OCR for s in ('unet', 'diff') if greedy[f'{m}_{s}'][i]}
        pool.append(sorted(c))
    lp = {m: ctc_lp(mod, crops_d, pool) for m, mod in OCR.items()}
    bands = line_bands(ink_d)
    if len(bands) != n:
        cy = GEOM[font]['line_centres']; bands = [(cy[i] if i < len(cy) else cy[-1], GEOM[font]['cx']) for i in range(n)]
    cur = list(greedy['mamba_diff'])
    def band(i): cy = bands[i][0]; return int(max(0, cy - 330)), int(min(H, cy + 330))
    shift = [score(Y, None, conv_line(cur[i] or 'a', font, *bands[i]), *band(i))[1] for i in range(n)]
    lines = []
    for i in range(n):
        oth = [torch.roll(conv_line(cur[j] or 'a', font, *bands[j]), shift[j], (0, 1)) for j in range(n) if j != i]; oth = sum(oth) if oth else None
        y0, y1 = band(i); ph = [score(Y, oth, conv_line(t, font, *bands[i]), y0, y1, shift[i])[0] for t in pool[i]]
        lines.append(dict(cands=pool[i], phys=ph, lp_crnn=lp['crnn'][i], lp_mamba=lp['mamba'][i]))
    feats.append(dict(id=r['id'], set=r['set'], font=font, truth_lines=truth_lines, greedy={k_: v for k_, v in greedy.items() if not k_.startswith('beams_')}, lines=lines))
    log(f"{k + 1}/{len(vrows) + len(rows)}", r['set'], r['id'], 'pool', [len(x) for x in pool], 'truth_in_pool', [t in pool[i] for i, t in enumerate(truth_lines[:n])], f'{time.time() - T0:.0f}s')
    json.dump(feats, open(OUT / 'features.json', 'w'))

# ---------- choose the weight on validation, apply to test ----------
def pick(L_, lam, mu):
    """J = physics_rel_sse - lam * (lp_crnn + lp_mamba) / 1000 ;  lam = inf -> OCR only (mu unused kept for clarity)."""
    ph = np.array(L_['phys']); lpv = np.array(L_['lp_crnn']) + np.array(L_['lp_mamba'])
    J = -lpv if lam == 'ocr' else ph - lam * lpv / 1000
    return L_['cands'][int(np.argmin(J))]
def acc(rr, fn): return 1 - float(np.mean([cer(' '.join(fn(f)), ' '.join(f['truth_lines'])) for f in rr]))
V = [f for f in feats if f['set'] == 'val']; Tt = [f for f in feats if f['set'] == 'test']
grid = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 'ocr']
val_curve = {str(l): round(acc(V, lambda f, l=l: [pick(x, l, 0) for x in f['lines']]), 4) for l in grid}
best = max(grid, key=lambda l: val_curve[str(l)]); log('VAL curve', val_curve, 'best', best)
methods = {'greedy_crnn_unet': lambda f: f['greedy']['crnn_unet'], 'greedy_mamba_unet': lambda f: f['greedy']['mamba_unet'],
           'greedy_crnn_diffusion': lambda f: f['greedy']['crnn_diff'], 'greedy_mamba_diffusion': lambda f: f['greedy']['mamba_diff'],
           'ocr_rerank': lambda f: [pick(x, 'ocr', 0) for x in f['lines']], 'physics_rerank': lambda f: [pick(x, 0, 0) for x in f['lines']],
           'combined_val_tuned': lambda f: [pick(x, best, 0) for x in f['lines']]}
summ = {'level': L, 'val_images': len(V), 'test_images': len(Tt), 'val_curve_lambda': val_curve, 'chosen_lambda': best,
        'note': 'character accuracy = 1 - CER on the 3-line text; HDC pass rule >= 0.70; lambda chosen on validation only'}
for scope, rr in [('test_all', Tt), ('test_Times', [f for f in Tt if f['font'] == 'Times']), ('test_Verdana', [f for f in Tt if f['font'] == 'Verdana']), ('val_all', V)]:
    summ[scope] = {m: round(acc(rr, fn), 4) for m, fn in methods.items()}
    summ[scope]['truth_in_pool'] = round(float(np.mean([t in f['lines'][i]['cands'] for f in rr for i, t in enumerate(f['truth_lines'][:len(f['lines'])])])), 4)
(OUT / 'SUMMARY.json').write_text(json.dumps(summ, indent=2)); log('SUMMARY', json.dumps(summ, indent=1))
