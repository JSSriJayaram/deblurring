"""Text scale from the line pitch: the vertical ink profile of a document is periodic with the line spacing,
and blur does not move line centres, so the pitch survives heavy defocus. Pitch = first autocorrelation peak
after the first trough. Scale = pitch / reference pitch (measured on sharp training photos)."""
import numpy as np
from scipy import ndimage
def line_pitch(y, lo=30, hi=1000):
    a = np.asarray(y, np.float64); prof = -(a - np.median(a)).mean(1); prof = prof - ndimage.uniform_filter1d(prof, 801, mode='nearest')
    prof = prof - prof.mean(); ac = np.correlate(prof, prof, 'full')[len(prof) - 1:]; ac = ndimage.uniform_filter1d(ac / ac[0], 9)
    hi = min(hi, len(ac) - 2); k = lo
    while k < hi and ac[k + 1] < ac[k]: k += 1          # walk down to the first trough
    if k >= hi: return np.nan
    j = None                                            # FIRST clear peak after it (with 3 lines, 2x pitch is also a peak)
    for i in range(k + 1, hi):
        if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.05: j = i; break
    if j is None: return np.nan
    if j + 1 < len(ac):                                   # parabolic refinement
        d = ac[j - 1] - 2 * ac[j] + ac[j + 1]; j = j + (0.5 * (ac[j - 1] - ac[j + 1]) / d if d != 0 else 0)
    return float(j)

def ink_profile(y):
    a = np.asarray(y, np.float64); p = -(a - np.median(a)).mean(1); return p - np.median(p)
def make_template(sharp_imgs):
    """Mean vertical ink profile of sharp photos, centred on its centre of mass."""
    ps = []
    for s in sharp_imgs:
        p = np.clip(ink_profile(s), 0, None); c = (p * np.arange(len(p))).sum() / p.sum(); ps.append(np.interp(np.arange(-900, 901), np.arange(len(p)) - c, p, 0, 0))
    return np.mean(ps, 0)
def fit_scale(y, r_obs, template, scales=np.arange(0.4, 2.21, 0.01)):
    """Zoom factor s such that template scaled by s and blurred vertically by a disk of radius r_obs (its 1-D
    projection is a semicircle) best matches the photo's ink profile (amplitude, offset and shift free)."""
    p = ink_profile(y); n = len(p); best = (np.inf, 1.0)
    r = max(r_obs, 1.0); t = np.arange(-int(r), int(r) + 1); kern = np.sqrt(np.clip(1 - (t / r) ** 2, 0, None)); kern /= kern.sum()
    for s in scales:
        x = np.arange(-900, 901); ts = np.interp(x / s, x, template, 0, 0)
        m = np.convolve(ts, kern, 'same')
        cc = np.correlate(p - p.mean(), m - m.mean(), 'full'); sh = int(np.argmax(cc)) - (len(m) - 1)
        mm = np.zeros(n); src = np.arange(len(m)) + sh; ok = (src >= 0) & (src < n); mm[src[ok]] = m[ok]
        A = np.stack([mm, np.ones(n)], 1); coef, *_ = np.linalg.lstsq(A, p, rcond=None); err = float(((A @ coef - p) ** 2).mean())
        if coef[0] > 0 and err < best[0]: best = (err, float(s))
    return best[1]
