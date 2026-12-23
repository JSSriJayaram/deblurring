#!/usr/bin/env python3
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import f1_score
from skimage.metrics import structural_similarity as calc_ssim

# ✏️ YOUR PATHS
INPUT_DIR  = '/Users/apple/Documents/my stuffs/steps_0_to_4/testee'
OUTPUT_DIR = './edge_outputs'
SAVE_DIR   = './edge_checkpoints'
IMG_EXTS   = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f'✅ Device: {device}')
os.makedirs(f'{OUTPUT_DIR}/edge_maps', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/visuals',   exist_ok=True)

# ── MODEL ─────────────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=True)
        self.bn   = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)

class DoubleConvBlock(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = ConvBlock(in_ch, mid_ch, 3, stride=stride, padding=1)
        self.conv2 = ConvBlock(mid_ch, out_ch, 3, padding=1)
    def forward(self, x):
        return self.conv2(self.conv1(x))

class DexiNedBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 4
        self.b1 = ConvBlock(in_ch, mid, 1)
        self.b2 = nn.Sequential(ConvBlock(in_ch, mid, 1), ConvBlock(mid, mid, 3, padding=1))
        self.b3 = nn.Sequential(ConvBlock(in_ch, mid, 1), ConvBlock(mid, mid, 5, padding=2))
        self.b4 = nn.Sequential(ConvBlock(in_ch, mid, 1), ConvBlock(mid, mid, 7, padding=3))
        self.fuse = ConvBlock(mid*4, out_ch, 1)
    def forward(self, x):
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1))

class DexiNed(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = DoubleConvBlock(3,   32,  64,  stride=2)
        self.block2 = DoubleConvBlock(64,  128, 128, stride=2)
        self.block3 = DexiNedBlock(128, 256)
        self.block4 = DexiNedBlock(256, 256)
        self.block5 = DexiNedBlock(256, 512)
        self.block6 = DexiNedBlock(512, 512)
        self.side1  = nn.Conv2d(64,  1, 1)
        self.side2  = nn.Conv2d(128, 1, 1)
        self.side3  = nn.Conv2d(256, 1, 1)
        self.side4  = nn.Conv2d(256, 1, 1)
        self.side5  = nn.Conv2d(512, 1, 1)
        self.side6  = nn.Conv2d(512, 1, 1)
        self.fuse   = nn.Conv2d(6,   1, 1)

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]
        b1 = self.block1(x); b2 = self.block2(b1)
        b3 = self.block3(b2); b4 = self.block4(b3)
        b5 = self.block5(b4); b6 = self.block6(b5)
        def up(t): return F.interpolate(t, (H,W), mode='bilinear', align_corners=False)
        s1,s2,s3,s4,s5,s6 = up(self.side1(b1)), up(self.side2(b2)), up(self.side3(b3)), \
                              up(self.side4(b4)), up(self.side5(b5)), up(self.side6(b6))
        fused = self.fuse(torch.cat([s1,s2,s3,s4,s5,s6], dim=1))
        return [torch.sigmoid(s) for s in [s1,s2,s3,s4,s5,s6]], torch.sigmoid(fused)

# ── LOAD MODEL ────────────────────────────────────────────────
ckpt  = torch.load(f'{SAVE_DIR}/dexined_best.pth', map_location=device, weights_only=False)
model = DexiNed().to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()
print(f"✅ Loaded model from epoch {ckpt['epoch']} | Val loss: {ckpt['val_loss']:.4f}")

# ── INFERENCE ─────────────────────────────────────────────────
def load_tif(path):
    arr = np.array(Image.open(path)).astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr

paths = sorted([
    os.path.join(INPUT_DIR, f)
    for f in os.listdir(INPUT_DIR)
    if os.path.splitext(f)[1].lower() in IMG_EXTS
])
print(f'📁 Processing {len(paths)} images...')

for path in paths:
    fname  = os.path.basename(path)
    stem   = os.path.splitext(fname)[0]
    img_np = load_tif(path)

    img_t        = torch.from_numpy(img_np.transpose(2,0,1)).unsqueeze(0).to(device)
    _, _, H, W   = img_t.shape
    pad_h        = (8 - H % 8) % 8
    pad_w        = (8 - W % 8) % 8
    img_t        = F.pad(img_t, (0, pad_w, 0, pad_h), mode='reflect')

    with torch.no_grad():
        _, fused = model(img_t)

    edge_np = fused.squeeze().cpu().numpy()[:H, :W]

    # Save edge map
    Image.fromarray((edge_np * 255).astype(np.uint8)).save(
        f'{OUTPUT_DIR}/edge_maps/{stem}_edge.png')

    # Save visual
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img_np);               axes[0].set_title('Blurred Input'); axes[0].axis('off')
    axes[1].imshow(edge_np, cmap='gray'); axes[1].set_title('DexiNed Edges'); axes[1].axis('off')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/visuals/{stem}.png', dpi=120, bbox_inches='tight')
    plt.close()
    # ── METRICS ───────────────────────────────────────────────
    from sklearn.metrics import f1_score
    from skimage.metrics import structural_similarity as calc_ssim

    # Canny as reference
    gray     = (img_np.mean(axis=2) * 255).astype(np.uint8)
    gray     = cv2.GaussianBlur(gray, (5,5), 0)
    canny    = cv2.Canny(gray, 30, 100)
    canny_f  = (canny / 255.0).astype(np.float32)

    # Threshold DexiNed
    pred_bin = (edge_np > 0.7).astype(np.float32)

    # F1
    f1   = f1_score(canny_f.flatten() > 0,
                    pred_bin.flatten() > 0,
                    zero_division=0)
    prec = (pred_bin * canny_f).sum() / (pred_bin.sum() + 1e-6)
    rec  = (pred_bin * canny_f).sum() / (canny_f.sum()  + 1e-6)

    # SSIM between DexiNed edge map and Canny edge map
    ssim_score = calc_ssim(canny_f, edge_np, data_range=1.0)

    print(f'  ✅ {fname}')
    print(f'     Precision : {prec:.3f}')
    print(f'     Recall    : {rec:.3f}')
    print(f'     F1        : {f1:.3f}')
    print(f'     SSIM      : {ssim_score:.3f}')

print(f'\n🎉 Done!')
print(f'   Edge maps → {OUTPUT_DIR}/edge_maps/')
print(f'   Visuals   → {OUTPUT_DIR}/visuals/')