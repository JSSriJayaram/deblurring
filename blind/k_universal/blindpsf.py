"""Blind defocus-PSF estimation for document photos (no calibration photo, no sharp image).
Model: blurred = disk_r * sharp + noise. In the Fourier domain the radially averaged power is
P(f) = g * |D_r(f)|^2 * S(f) + n, where D_r(f) = 2 J1(2 pi f r) / (2 pi f r) is the disk's transfer
function and S(f) is a prior spectrum of sharp text (measured on sharp photos). r is found by a grid
search; g and n are fitted by weighted least squares for every r."""
import numpy as np
from scipy.special import j1
from scipy import ndimage
def radial_power(img, nb=400):
    a = img.astype(np.float64); a = a - ndimage.uniform_filter(a, 3) * 0 - a.mean()
    h, w = a.shape; win = np.outer(np.hanning(h), np.hanning(w)); a = a * win
    N = 4096; F = np.fft.rfft2(a, s=(N, N)); P = (np.abs(F) ** 2) / (win ** 2).sum()
    fy = np.fft.fftfreq(N)[:, None]; fx = np.fft.rfftfreq(N)[None, :]; fr = np.sqrt(fy ** 2 + fx ** 2)
    edges = np.geomspace(1.5 / N, 0.5, nb + 1); idx = np.digitize(fr.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nb); s = np.bincount(idx[ok], P.ravel()[ok], nb); c = np.bincount(idx[ok], None, nb)
    f = np.sqrt(edges[:-1] * edges[1:]); m = c > 0
    return f[m], s[m] / c[m]
def disk_otf2(f, r):
    x = 2 * np.pi * f * r; x = np.where(x == 0, 1e-9, x); return (2 * j1(x) / x) ** 2
def estimate_radius(img, prior_f, prior_P, rmin=2, rmax=320, fmax=0.25, return_curve=False):
    f, P = radial_power(img); S = np.interp(np.log(f), np.log(prior_f), np.log(prior_P)); S = np.exp(S)
    m = (f < fmax); f, P, S = f[m], P[m], S[m]
    best = None; curve = []
    for r in np.arange(rmin, rmax, 0.5):
        a = disk_otf2(f, r) * S
        A = np.stack([a / P, 1 / P], 1); coef, *_ = np.linalg.lstsq(A, np.ones_like(P), rcond=None)
        g, n = max(coef[0], 1e-12), max(coef[1], 0.0)
        err = float(np.mean(np.log((g * a + n) / P) ** 2)); curve.append((r, err))
        if best is None or err < best[1]: best = (r, err, g, n)
    return (best, curve) if return_curve else best
def sharp_prior(imgs):
    fs, Ps = zip(*[radial_power(i) for i in imgs]); return fs[0], np.exp(np.mean([np.log(p) for p in Ps], 0))
