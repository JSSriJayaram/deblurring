# Fine-tune our CRNN on U-Net-restored photos of levels 15-19 (it was trained on level-12 style output).
# Train lines: restored training photos (split.json train ids) + sharp lines for rehearsal. Select on restored validation ids.
# Report: greedy CRNN character accuracy on the official 40 test images per level, before vs after.
import sys, glob, json, re, math, random, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
def one(pat):
    h = [p for p in glob.glob(pat, recursive=True) if '/._' not in p and '__MACOSX' not in p]; assert h, pat
    return Path(sorted(h, key=len)[0])
PK = one('/kaggle/input/**/ocr_lib.py').parent; sys.path.insert(0, str(PK)); import hdc_restore as R; import ocr_lib as O
DEV = torch.device('cuda'); OUT = Path('/kaggle/working'); random.seed(0); torch.manual_seed(0)
T0 = time.time()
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
def ink_of(img): o = img[0, 0].cpu().numpy(); return np.clip(np.median(o) - o, 0, None)
def crops_u8(ink):
    out = []
    for c in O.segment(ink):
        x, w = O.to_tensor(O.norm_line(c)); out.append(((x[0, :, :w].numpy() * 255).astype(np.uint8)))
    return out
data = {'train': [], 'val': [], 'sharp': []}; test = {}
for L in range(15, 20):
    blur, net = R.load_bundle(PK / f'level_{L}', DEV)
    sp = json.loads((PK / f'level_{L}' / 'split.json').read_text()); TR, VA = set(sp['train']), set(sp['validation'])
    root = one(f'/kaggle/input/**/step{L}/Times/CAM01').parents[1]
    for font in ['Times', 'Verdana']:
        ps, pb = R.load(one(str(root / font / 'CAM01' / '*_PSF.tif'))), R.load(one(str(root / font / 'CAM02' / '*_PSF.tif')))
        ps, pb = R.load(one(str(root / 'Times' / 'CAM01' / '*_PSF.tif'))), R.load(one(str(root / 'Times' / 'CAM02' / '*_PSF.tif')))  # as in U-Net training
        for p in sorted((root / font / 'CAM01').glob('*sample_*.tif')):
            if p.name.startswith('._'): continue
            rid = f"{font.lower()}_{int(re.search(r'sample_(\d+)', p.name).group(1)):04d}"
            st = 'train' if rid in TR else 'val' if rid in VA else None
            if st is None: continue
            tl = lines_of(p)
            _, img = R.restore(blur, net, R.load(root / font / 'CAM02' / p.name), ps, pb, DEV)
            cr = crops_u8(ink_of(img))
            if len(cr) == len(tl): data[st] += [(c, t, L) for c, t in zip(cr, tl)]
            if st == 'train' and L == 15:
                sc = crops_u8(np.clip(ps[0, 0].numpy() - R.load(p)[0, 0].numpy(), 0, None))
                if len(sc) == len(tl): data['sharp'] += list(zip(sc, tl, [0] * len(tl)))
    TPB = one(f'/kaggle/input/**/CAM02_blurred/**/*Step_{L}_PSF.tif'); TB = TPB.parent; TS = Path(str(TB).replace('CAM02_blurred', 'CAM01_focused'))
    ps, pb = R.load(TS / TPB.name), R.load(TPB); test[L] = []
    for p in sorted(TB.glob(f'*Step_{L}_*sample_*.tif')):
        if p.name.startswith('._'): continue
        _, img = R.restore(blur, net, R.load(p), ps, pb, DEV)
        test[L].append(dict(font='Times' if 'timesR' in p.name else 'Verdana', ink=ink_of(img), truth=norm(' '.join(lines_of(TS / p.name)))))
    log('level', L, {k: len(v) for k, v in data.items()}, 'test', len(test[L]))
    del blur, net; torch.cuda.empty_cache()
CIDX = {c: i + 1 for i, c in enumerate(O.CHARS)}
def batchify(items, aug):
    xs, ws, tg, tl = [], [], [], []
    for c, t, _ in items:
        a = torch.from_numpy(c.astype(np.float32) / 255)[None, None]
        if aug:
            wj = random.uniform(0.85, 1.15); nw = int(max(16, min(O.WMAX, round(a.shape[-1] * wj))))
            a = F.interpolate(a, size=(O.LH, nw), mode='bilinear', align_corners=False)
            a = (a.clamp(0, 1) ** random.uniform(0.7, 1.4)) * random.uniform(0.8, 1.0) + torch.randn_like(a) * random.uniform(0, 0.05)
        nw = a.shape[-1]; x = torch.zeros(1, O.LH, O.WMAX); x[..., :nw] = a[0].clamp(0, 1)
        ids = [CIDX[ch] for ch in t.replace(' ', '') if ch in CIDX]
        xs.append(x); ws.append(nw); tg += ids; tl.append(len(ids))
    return torch.stack(xs).to(DEV), ws, torch.tensor(tg), torch.tensor(tl)
@torch.no_grad()
def test_acc(m):
    m.eval(); res = {}
    for L, rows in test.items():
        a = [1 - lev(norm(O.read(m, r['ink'])), r['truth']) / max(1, len(r['truth'])) for r in rows]
        res[L] = dict(all=float(np.mean(a)), **{f: float(np.mean([x for x, r in zip(a, rows) if r['font'] == f])) for f in ['Times', 'Verdana']})
    return res
@torch.no_grad()
def val_acc(m):
    m.eval(); acc = {}
    for i in range(0, len(data['val']), 32):
        it = data['val'][i:i + 32]; x, ws, _, _ = batchify(it, False)
        for (c, t, L), pr in zip(it, O.decode(m(x).float(), ws)): acc.setdefault(L, []).append(1 - lev(pr, t.replace(' ', '')) / max(1, len(t.replace(' ', ''))))
    return float(np.mean([np.mean(v) for v in acc.values()])), {L: float(np.mean(v)) for L, v in acc.items()}
m = O.load(PK / 'crnn_robust.pt', 'crnn', DEV)
before = test_acc(m); vb = val_acc(m); log('BEFORE test', before, 'val', vb)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4); EP = 30
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=EP * (len(data['train']) // 24 + 1))
best = (vb[0], -1); torch.save(m.state_dict(), OUT / 'crnn_l15_19.pt'); hist = []
for ep in range(EP):
    m.train(); pool = data['train'] + random.sample(data['sharp'], min(len(data['sharp']), len(data['train']) // 4)); random.shuffle(pool); ls = []
    for i in range(0, len(data['train']), 24):
        x, ws, tg, tl = batchify(pool[i:i + 24], True)
        lg = m(x).float().log_softmax(-1); Tn = torch.tensor([max(1, math.ceil(w / 4)) for w in ws])
        l = F.ctc_loss(lg.transpose(0, 1), tg, Tn, tl, zero_infinity=True)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5); opt.step(); sched.step(); ls.append(l.item())
    v = val_acc(m); hist.append(dict(ep=ep, loss=float(np.mean(ls)), val=v)); log('EP', hist[-1])
    if v[0] > best[0]: best = (v[0], ep); torch.save(m.state_dict(), OUT / 'crnn_l15_19.pt')
m.load_state_dict(torch.load(OUT / 'crnn_l15_19.pt')); after = test_acc(m)
R_ = dict(best_epoch=best[1], val_before=vb, val_best=best[0], test_before=before, test_after=after, lines={k: len(v) for k, v in data.items()}, hist=hist)
(OUT / 'ocr_ft.json').write_text(json.dumps(R_, indent=1)); log('AFTER', json.dumps(after)); log('BEFORE', json.dumps(before))
