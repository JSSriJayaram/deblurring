"""Reproduce HDC2021 U-Net deblurring results from a downloaded bundle, without retraining.

Each bundle folder (bundles/level_XX/) contains:
  forward.pt          701x701 blur kernel + radial distortion parameters
  unet.pt             trained U-Net weights
  hyperparameters.json, geometry_calibration.json, split.json, *_history.json
  results.json, test_outputs_metrics.json, validation_outputs_metrics.json   (scores to compare against)

Single image:
  python restore.py --bundle bundles/level_07 --blurred X.tif --psf-sharp CAM01_PSF.tif --psf-blurred CAM02_PSF.tif --out out.png
Whole external test set (re-computes PSNR, compares with the saved scores):
  python restore.py --bundle bundles/level_07 --test-root steps_5_to_9 --out-dir reproduced/level_07
"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

H, W, K = 1460, 2360, 701

class FFTConv2d(nn.Module):
    def __init__(s, k=K):
        super().__init__(); s.k = k; s.p = k // 2; s.weight = nn.Parameter(torch.zeros(1, 1, k, k))
    def forward(s, x):
        x = F.pad(x, (s.p,) * 4, mode='reflect'); ph, pw = x.shape[-2:]
        kp = F.pad(s.weight, (0, pw - s.k, 0, ph - s.k))
        y = torch.fft.irfftn(torch.fft.rfftn(x, dim=(-2, -1)) * torch.conj(torch.fft.rfftn(kp, dim=(-2, -1))), s=(ph, pw), dim=(-2, -1))
        return y[..., :ph - s.k + 1, :pw - s.k + 1].contiguous()

class BlurOp(nn.Module):
    def __init__(s, n=W, fac=1e-3):
        super().__init__(); s.n = n; s.conv2d = FFTConv2d()
        s.register_buffer('rd_fac', torch.tensor(fac)); s.rd_params = nn.Parameter(fac * torch.tensor([0.2, 0.2]))
        g = torch.linspace(-1, 1, n); gx, gy = torch.meshgrid(g, g, indexing='ij')
        s.register_buffer('gx', gx[None]); s.register_buffer('gy', gy[None]); s.register_buffer('rad', torch.sqrt(gx ** 2 + gy ** 2)[None])
    def grid(s, inv):
        f = 1 + s.rd_params[0] / s.rd_fac * s.rad ** 2 + s.rd_params[1] / s.rd_fac * s.rad ** 4
        x, y = (s.gx / f, s.gy / f) if inv else (s.gx * f, s.gy * f)
        return torch.cat([x[..., None], y[..., None]], -1).transpose(1, 2)
    def undistort(s, im):
        b, _, h, w = im.shape; v = (w - h) // 2
        p = F.pad(im, (0, 0, v, v), mode='reflect')
        o = F.grid_sample(p, s.grid(True).expand(b, -1, -1, -1), mode='bilinear', padding_mode='reflection', align_corners=False)
        return o[..., v:w - v, :]

class CB(nn.Sequential):
    def __init__(s, a, b):
        super().__init__(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(min(8, b), b), nn.LeakyReLU(0.1, True), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(min(8, b), b), nn.LeakyReLU(0.1, True))

class UNet(nn.Module):
    def __init__(s, b=16):
        super().__init__(); s.ip = nn.AvgPool2d(2); s.pool = nn.MaxPool2d(2)
        s.e1, s.e2, s.e3, s.e4, s.br = CB(1, b), CB(b, 2 * b), CB(2 * b, 4 * b), CB(4 * b, 8 * b), CB(8 * b, 16 * b)
        s.u4, s.d4 = nn.ConvTranspose2d(16 * b, 8 * b, 2, 2), CB(16 * b, 8 * b)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), CB(8 * b, 4 * b)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), CB(4 * b, 2 * b)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), CB(2 * b, b)
        s.rs, s.o = nn.ConvTranspose2d(b, b, 2, 2), nn.Conv2d(b, 1, 1)
    @staticmethod
    def m(x, r): return x if x.shape[-2:] == r.shape[-2:] else F.interpolate(x, size=r.shape[-2:], mode='bilinear', align_corners=False)
    def forward(s, x):
        size = x.shape[-2:]; x = s.ip(x)
        e1 = s.e1(x); e2 = s.e2(s.pool(e1)); e3 = s.e3(s.pool(e2)); e4 = s.e4(s.pool(e3)); br = s.br(s.pool(e4))
        d = s.d4(torch.cat([s.m(s.u4(br), e4), e4], 1)); d = s.d3(torch.cat([s.m(s.u3(d), e3), e3], 1))
        d = s.d2(torch.cat([s.m(s.u2(d), e2), e2], 1)); d = s.d1(torch.cat([s.m(s.u1(d), e1), e1], 1))
        return F.interpolate(s.o(s.m(s.rs(d), x)), size=size, mode='bilinear', align_corners=False)

def device():
    if torch.cuda.is_available(): return torch.device('cuda')
    if torch.backends.mps.is_available(): return torch.device('mps')
    return torch.device('cpu')

def load(path):
    with Image.open(path) as im:
        a = np.asarray(im.point(lambda v: v * (1.0 / 256.0)).convert('L'), dtype=np.uint8)
    assert a.shape == (H, W), (path, a.shape)
    return torch.from_numpy(a.astype(np.float32) / 255.0)[None, None]

def load_bundle(bundle, dev):
    fw = torch.load(Path(bundle) / 'forward.pt', map_location='cpu', weights_only=False)
    un = torch.load(Path(bundle) / 'unet.pt', map_location='cpu', weights_only=False)
    blur = BlurOp()
    with torch.no_grad():
        blur.conv2d.weight.copy_(fw['kernel'].float()[None, None]); blur.rd_params.copy_(fw['rd_params'])
    net = UNet(un['base']); net.load_state_dict(un['state'])
    return blur.to(dev).eval(), net.to(dev).eval()

@torch.no_grad()
def restore(blur, net, blurred, psf_sharp, psf_blurred, dev):
    b, ps, pb = blurred.to(dev), psf_sharp.to(dev), psf_blurred.to(dev)
    p = net(blur.undistort(b - pb)).float()
    return p, (p + ps).clamp(0, 1)

def u8(x): return (x[0, 0].cpu().numpy() * 255 + 0.5).astype(np.uint8)
def psnr(p, y): return float(10 * np.log10(1 / max(float(((p - y) ** 2).mean()), 1e-12)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--blurred'); ap.add_argument('--psf-sharp'); ap.add_argument('--psf-blurred'); ap.add_argument('--out')
    ap.add_argument('--test-root', help='folder containing CAM01_focused/ and CAM02_blurred/ for this level')
    ap.add_argument('--out-dir', default='reproduced')
    a = ap.parse_args(); dev = device(); blur, net = load_bundle(a.bundle, dev)
    level = json.loads((Path(a.bundle) / 'hyperparameters.json').read_text())['level']
    print('device', dev, 'level', level)
    if a.blurred:
        _, out = restore(blur, net, load(a.blurred), load(a.psf_sharp), load(a.psf_blurred), dev)
        Image.fromarray(u8(out)).save(a.out); print('saved', a.out); return
    root = Path(a.test_root); od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    def one(pattern):
        hits = [p for p in glob.glob(str(root / '**' / pattern), recursive=True) if '/._' not in p]
        assert len(hits) == 1, (pattern, hits); return Path(hits[0])
    pbp = one(f'CAM02_blurred/**/*Step_{level}_PSF.tif'); tb = pbp.parent; ts = Path(str(tb).replace('CAM02_blurred', 'CAM01_focused'))
    ps = load(ts / pbp.name); pb = load(pbp)
    saved = {r['id']: r for r in json.loads((Path(a.bundle) / 'test_outputs_metrics.json').read_text())['metrics']}
    rows = []
    for bp in sorted(tb.glob(f'*Step_{level}_*sample_*.tif')):
        if bp.name.startswith('._'): continue
        font = 'times' if 'timesR' in bp.name else 'verdana'
        num = int(re.search(r'sample_(\d+)', bp.name).group(1)); sid = f'{font}_{num:04d}'
        sp = ts / bp.name
        p, out = restore(blur, net, load(bp), ps, pb, dev)
        Image.fromarray(u8(out)).save(od / f'{sid}_deblurred.png')
        val = psnr(p.cpu(), load(sp) - ps); ref = saved.get(sid, {}).get('psnr_restored')
        rows.append(dict(id=sid, psnr=val, saved_psnr=ref)); print(sid, round(val, 3), 'saved', None if ref is None else round(ref, 3))
    diff = [abs(r['psnr'] - r['saved_psnr']) for r in rows if r['saved_psnr'] is not None]
    summary = dict(level=level, images=len(rows), mean_psnr=float(np.mean([r['psnr'] for r in rows])),
                   max_abs_diff_vs_saved_db=float(max(diff)) if diff else None, rows=rows)
    (od / 'reproduced_metrics.json').write_text(json.dumps(summary, indent=2))
    print('mean PSNR', round(summary['mean_psnr'], 3), '| max difference vs saved', summary['max_abs_diff_vs_saved_db'])

if __name__ == '__main__':
    main()
