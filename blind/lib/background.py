"""Paper-background estimation for a blurred document photo WITHOUT a calibration photo.
Camera vignetting is modelled as radial fall-off a + b r^2 + c r^4 + d r^6 around a free centre plus a linear
tilt (cos^4-law style), fitted robustly on paper pixels only (pixels darker than the fit are treated as ink and
dropped, iteratively). The text region is excluded more strongly by dilating the ink mask by the estimated
blur radius, since blurred ink spreads by that much."""
import numpy as np
from scipy import ndimage, optimize
def estimate_background(img, r_blur=0.0, ds=8, iters=6):
    a = img.astype(np.float64); H, W = a.shape; s = a[::ds, ::ds]; h, w = s.shape
    yy, xx = np.mgrid[:h, :w]; yy = (yy - h / 2) / (w / 2); xx = (xx - w / 2) / (w / 2)
    def model(p, X, Y):  # d fixed at 0
        a0, b, c, d, cx, cy, tx, ty = p; r2 = (X - cx) ** 2 + (Y - cy) ** 2
        return (a0 + b * r2 + c * r2 ** 2 + d * r2 ** 3) * (1 + tx * X + ty * Y)
    p = np.array([np.percentile(s, 90), -0.1, -0.01, 0, 0, 0, 0, 0], float); m = np.ones_like(s, bool)
    lo = [0, -2, -2, -1e-9, -0.3, -0.3, -0.3, -0.3]; hi = [1.5, 0, 0, 1e-9, 0.3, 0.3, 0.3, 0.3]  # brightness only falls off away from the centre
    for _ in range(iters):
        res = optimize.least_squares(lambda q: (model(q, xx[m], yy[m]) - s[m]), np.clip(p, lo, hi), bounds=(lo, hi), loss='soft_l1', f_scale=0.01); p = res.x
        resid = s - model(p, xx, yy); sd = 1.4826 * np.median(np.abs(resid[m]))
        ink = resid < -2.5 * sd
        grow = max(1, int(round(r_blur / ds)))
        m = ~ndimage.binary_dilation(ink, iterations=grow)
        if m.mean() < 0.15: m = ~ink
    Y, X = np.mgrid[:H, :W]; Y = (Y - H / 2) / (W / 2); X = (X - W / 2) / (W / 2)
    return model(p, X, Y).astype(np.float32), m
