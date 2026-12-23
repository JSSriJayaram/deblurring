"""Measure the true blur radius from HDC's calibration photos (a black dot, a horizontal and a vertical black line) and compare
with the blind estimate made from ordinary text photos. Model: sharp target convolved with a disk of radius r, plus a smooth
quadratic background; r from a grid search, linear terms by least squares. Photos are 1/4 size, radii are reported in full pixels."""
import json, numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import shift
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = np.load('out_check/calib.npz'); P = {p['level']: p['r_blind_median'] for p in json.load(open('out_blind2/blind2.json'))['psf']}
g = lambda k: d[k].astype(np.float64)
def disk(r, n=81):
    c = (np.arange(n * 4) + .5) / 4 - n / 2; y, x = np.meshgrid(c, c); k = (x * x + y * y <= r * r).astype(float).reshape(n, 4, n, 4).mean((1, 3)); return k / k.sum()
RR = np.arange(.5, 80, .25)
def line(L, ax):  # ax 1: vertical line -> column profile; rows around the dot are skipped
    k = 'LSF_Y' if ax == 1 else 'LSF_X'; o = 'LSF_X' if ax == 1 else 'LSF_Y'; ref = g(f'blur_{k}_{L}') - g(f'blur_{o}_{L}'); s = g(f'sharp_{k}_{L}') - g(f'sharp_{o}_{L}')
    H, W = ref.shape; sel = np.r_[40:100, 260:325] if ax == 1 else np.r_[60:200, 390:530]
    a = ref[sel].mean(0) if ax == 1 else ref[:, sel].mean(1); t = s[sel].mean(0) if ax == 1 else s[:, sel].mean(1); t = np.clip(np.median(t) - t, 0, None); t[t < .15 * t.max()] = 0
    n = len(a); x = np.arange(n) / n - .5; lo, hi = 50, n - 50; best = (9e9,)
    for r in RR:
        u = np.arange(-90, 91); q = np.array([np.sqrt(np.clip(1 - ((v + np.linspace(-.5, .5, 9)) / r) ** 2, 0, None)).mean() for v in u]); m = np.convolve(t, q / q.sum(), 'same')
        for sh in range(-14, 15, 2):
            A = np.stack([np.roll(m, sh), np.ones(n), x, x * x], 1)[lo:hi]; c, *_ = np.linalg.lstsq(A, a[lo:hi], rcond=None); e = ((A @ c - a[lo:hi]) ** 2).mean()
            if c[0] < 0 and e < best[0]: best = (e, r, sh, a, np.stack([np.roll(m, sh), np.ones(n), x, x * x], 1) @ c)
    return best
def dot(L):
    b, s = g(f'blur_PSF_{L}'), g(f'sharp_PSF_{L}'); t = np.median(s) - s; t[t < .4] = 0; cy, cx = [int(v.mean()) for v in np.nonzero(t)]; w = 95
    sl = np.s_[cy - w:cy + w + 1, cx - w:cx + w + 1]; a, t = b[sl], t[sl]; n = 2 * w + 1; y, x = np.mgrid[:n, :n] / n - .5; B = [np.ones_like(x), x, y, x * x, y * y, x * y]; best = (9e9,)
    for r in RR[RR < 66][::2]:
        m0 = fftconvolve(t, disk(r, 2 * int(r + 2) + 1), 'same')
        bg = np.stack([v.ravel() for v in B], 1)
        for sy in range(-12, 13, 4):
            for sx in range(-12, 13, 4):
                A = np.c_[np.roll(m0, (sy, sx), (0, 1)).ravel(), bg][::3]; c, *_ = np.linalg.lstsq(A, a.ravel()[::3], rcond=None); e = ((A @ c - a.ravel()[::3]) ** 2).mean()
                if c[0] < 0 and e < best[0]: best = (e, r, (sy, sx), a - (bg @ c[1:]).reshape(n, n), c[0])
    return best
rows = []; keep = {}
for L in range(20):
    v, h, p = line(L, 1), line(L, 0), dot(L); m = float(np.mean([v[1], h[1]]) * 4)
    rows.append(dict(level=L, r_vertical_line=v[1] * 4, r_horizontal_line=h[1] * 4, r_dot=p[1] * 4, r_measured=m, r_blind=P[L], error_pct=100 * (P[L] / m - 1))); keep[L] = (v, p)
    print('L%2d line V %6.1f H %6.1f | dot %6.1f | blind %6.1f | %+.0f%%' % (L, v[1] * 4, h[1] * 4, p[1] * 4, P[L], rows[-1]['error_pct']), flush=True)
json.dump(rows, open('task3_psf_check/psf_check.json', 'w'), indent=1)
fig, ax = plt.subplots(2, 5, figsize=(20, 8))
for a, L in zip(ax.T, (3, 7, 10, 13, 15)):
    v, p = keep[L]; im = p[3]; a[0].imshow(im, cmap='gray'); c = (95 + p[2][1], 95 + p[2][0]); a[0].add_patch(plt.Circle(c, P[L] / 4, fill=False, color='#00c853', lw=2.5)); a[0].set_title(f'Level {L}: photographed dot\ngreen = blind estimate, r = {P[L]:.0f} px', fontsize=13); a[0].axis('off')
    x = (np.arange(len(v[3])) - 295) * 4; a[1].plot(x, v[3], color='#888', label='photographed line'); a[1].plot(x, v[4], color='#c62828', label=f'disk model, r = {v[1]*4:.0f} px'); a[1].set_xlim(-400, 400); a[1].legend(fontsize=10); a[1].set_xlabel('position (px)')
plt.tight_layout(); plt.savefig('task3_psf_check/psf_check.png', dpi=90)
