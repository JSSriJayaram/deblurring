import sys; sys.argv = ['x']
exec(open('kernel_check.py').read().split("L = lambda p")[0])
from PIL import Image
L = lambda p: np.asarray(Image.open(p), np.float64) / 255
imgs = [L(f'{D}/level_{l:02d}/1_gt_sharp.png') for l in [0, 5, 9, 14, 17]]
def est_multi(pairs, lam):
    num = 0; den = 0
    for s, b in pairs:
        s = s - s.mean(); b = b - b.mean(); w = np.outer(np.hanning(s.shape[0]), np.hanning(s.shape[1]))
        S = np.fft.rfft2(s * w); Bf = np.fft.rfft2(b * w); num = num + np.conj(S) * Bf; den = den + np.abs(S) ** 2
    H, W = s.shape; k = np.fft.fftshift(np.fft.irfft2(num / (den + lam * den.mean()), s=(H, W)))
    cy, cx = H // 2, W // 2; k = k[cy - K // 2:cy + K // 2 + 1, cx - K // 2:cx + K // 2 + 1]; k = np.clip(k, 0, None); return k / k.sum()
for kname, k in [('disk40', disk(40)), ('disk160', disk(160)), ('L7', real_kernel('/Users/apple/Documents/final/hdc_unet_all_levels/bundles/level_07/forward.pt'))]:
    pairs = [(s, conv(s, k) + rng.normal(0, 0.01, s.shape)) for s in imgs]
    for lam in [1e-3, 1e-2, 1e-1, 1.0]:
        kh = est_multi(pairs, lam); print(kname, lam, 'rel_err %.3f' % (np.linalg.norm(kh - k) / np.linalg.norm(k)), 'r', disk_radius(kh), 'true r', disk_radius(k), flush=True)
