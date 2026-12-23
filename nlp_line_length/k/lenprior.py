# "Language prior" for HDC2021: the texts are random characters (no words), but every line has a fixed format:
# ~10 characters. We decode CTC with an exact length constraint (Viterbi over alignments with exactly n labels)
# and a length prior P(n) counted from TRAINING text files only. Compared with greedy CTC on the 40 test images, levels 15-19.
import sys, glob, json, re, math, collections
from pathlib import Path
import numpy as np, torch
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/ocr_lib.py').parent; sys.path.insert(0, str(PK)); import hdc_restore as R; import ocr_lib as O
DEV = torch.device('cuda')
def norm(s): return ' '.join(s.split())
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): q[j] = min(q[j - 1] + 1, d[j] + 1, d[j - 1] + (x != y))
        d = q
    return d[-1]
def lines_of(p): return [x.strip() for x in Path(p).with_suffix('.txt').read_text(errors='ignore').splitlines() if x.strip()]
def ink_of(img): o = img[0, 0].cpu().numpy(); return np.clip(np.median(o) - o, 0, None)
NEG = -1e9
def viterbi_len(lp, n):
    """best label sequence with exactly n labels under CTC (blank=0). lp: T x C log-probs. returns (score, ids)."""
    T, C = lp.shape
    if n == 0: return float(lp[:, 0].sum()), []
    # states: after emitting k labels, either in blank (b[k]) or on label c (a[k, c])
    a = np.full((n + 1, C), NEG); b = np.full(n + 1, NEG); b[0] = lp[0, 0]; a[1, 1:] = lp[0, 1:]
    bpa = np.zeros((T, n + 1, C), np.int32)  # backpointer for entering a[k,c]: -1 stay, -2 from blank, >=0 from label
    bpb = np.zeros((T, n + 1), np.int32)     # backpointer for b[k]: -1 from blank, c from label c
    for t in range(1, T):
        na = np.full_like(a, NEG); nb = np.full_like(b, NEG)
        # blank: from blank or from any label at same k
        ab = a.max(1); arg = a.argmax(1)
        useb = b >= ab; nb = np.where(useb, b, ab) + lp[t, 0]; bpb[t] = np.where(useb, -1, arg)
        # label c at k: stay on c (same k) | from blank at k-1 | from label c'!=c at k-1
        stay = a
        fromb = np.full_like(a, NEG); fromb[1:] = b[:-1, None]
        prev = a[:-1]  # k-1
        top2 = np.argsort(prev, 1)[:, -2:]; best_i = top2[:, 1]; sec_i = top2[:, 0]
        bestv = prev[np.arange(n), best_i]; secv = prev[np.arange(n), sec_i]
        froml = np.full_like(a, NEG); src = np.zeros_like(a, dtype=np.int32)
        cs = np.arange(C)[None]
        fl = np.where(cs == best_i[:, None], secv[:, None], bestv[:, None]); fs = np.where(cs == best_i[:, None], sec_i[:, None], best_i[:, None])
        froml[1:] = fl; src[1:] = fs
        cand = np.stack([stay, fromb, froml]); w = cand.argmax(0); na = cand.max(0) + lp[t][None]
        na[:, 0] = NEG; na[0] = NEG
        bpa[t] = np.where(w == 0, -1, np.where(w == 1, -2, src)); a, b = na, nb
    # backtrack
    k = n; c = int(a[n].argmax()); score = a[n, c]; inb = False
    if b[n] > score: score = b[n]; inb = True
    ids = []; t = T - 1
    while t >= 0:
        if inb:
            p = bpb[t, k]
            if t == 0: break
            if p == -1: t -= 1; continue
            c = int(p); inb = False; t -= 1; continue
        if not ids or ids[-1] is not None and (len(ids) == 0 or True):
            pass
        p = bpa[t, k, c]
        if p == -1: t -= 1; continue
        ids.append(c); k -= 1
        if t == 0: break
        if p == -2: inb = True
        else: c = int(p)
        t -= 1
    return float(score), ids[::-1]
def line_lps(m, crops):
    xs, ws = zip(*[O.to_tensor(O.norm_line(c)) for c in crops])
    with torch.no_grad(): lg = m(torch.stack(xs).to(DEV)).float().log_softmax(-1).cpu().numpy()
    return [lg[i, :max(1, math.ceil(ws[i] / 4))] for i in range(len(crops))]
# length prior from training texts (levels 15-19 training photos; no test text used)
cnt = collections.Counter()
for L in range(15, 20):
    root = one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[1]
    for f in glob.glob(str(root / '*' / 'CAM01' / '*.txt')):
        for l in lines_of(f): cnt[len(l.replace(' ', ''))] += 1
tot = sum(cnt.values()); PRIOR = {n: math.log((cnt[n] + 0.5) / (tot + 8)) for n in range(4, 14)}
print('length prior (train texts)', dict(sorted(cnt.items())), flush=True)
models = {'crnn_original': O.load(PK / 'crnn_robust.pt', 'crnn', DEV)}
ft = glob.glob('/kaggle/input/**/crnn_l15_19.pt', recursive=True)
if ft: m2 = O.load(PK / 'crnn_robust.pt', 'crnn', DEV); m2.load_state_dict(torch.load(ft[0], map_location=DEV)); m2.eval(); models['crnn_finetuned'] = m2
CH = O.CHARS; res = {}
for L in range(15, 20):
    blur, net = R.load_bundle(PK / f'level_{L}', DEV)
    TPB = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); TB = TPB.parent; TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused'))
    ps, pb = R.load(TS / TPB.name), R.load(TPB); acc = collections.defaultdict(list)
    for p in sorted(TB.glob(f'*Step_{L}_*sample_*.tif')):
        if p.name.startswith('._'): continue
        _, img = R.restore(blur, net, R.load(p), ps, pb, DEV); crops = O.segment(ink_of(img)); truth = norm(' '.join(lines_of(TS / p.name)))
        for mn, m in models.items():
            lps = line_lps(m, crops); g, c = [], []
            for lp in lps:
                g.append(O.decode(torch.from_numpy(lp)[None], [4 * lp.shape[0]])[0])
                best = max(((viterbi_len(lp, n)[0] + PRIOR[n], n) for n in range(6, 13) if n <= lp.shape[0]), default=(0, 0))
                c.append(''.join(CH[i - 1] for i in viterbi_len(lp, best[1])[1]))
            for k, txt in [('greedy', g), ('length_prior', c)]:
                # truth has spaces the CRNN never outputs; compare without spaces
                tt = truth.replace(' ', ''); pp = ''.join(txt); acc[f'{mn}/{k}'].append(1 - lev(pp, tt) / max(1, len(tt)))
    res[L] = {k: float(np.mean(v)) for k, v in acc.items()}; print('LEVEL', L, res[L], flush=True)
    del blur, net; torch.cuda.empty_cache()
Path('/kaggle/working/lenprior.json').write_text(json.dumps(dict(prior=dict(cnt), results=res), indent=1))
