#!/usr/bin/env python3
"""
DexiNed — Train from Scratch on M4 Mac
========================================
Strategy : Canny edge maps as pseudo ground truth labels
Platform : M4 MacBook Air (Apple MPS GPU)
Input    : Blurred .tif images
Output   : Trained model + edge maps + visual comparisons
"""

import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt
import cv2   # for Canny pseudo labels


# ==============================================================
# CONFIGURATION
# ==============================================================
INPUT_DIR   = '/Users/apple/Documents/my stuffs/steps_0_to_4/blurred'     # ✏️ your blurred .tif images
OUTPUT_DIR  = './edge_outputs'
SAVE_DIR    = './edge_checkpoints'
IMG_EXTS    = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}

PATCH_SIZE  = 256
BATCH_SIZE  = 2
NUM_EPOCHS  = 100
LR          = 1e-3
VAL_SPLIT   = 0.1

# Canny thresholds for pseudo labels
CANNY_LOW   = 30
CANNY_HIGH  = 100

# Device
if torch.backends.mps.is_available():
    device = torch.device('mps')
    print('✅ Using Apple MPS (M4 GPU)')
else:
    device = torch.device('cpu')
    print('⚠️  Using CPU')

os.makedirs(OUTPUT_DIR,  exist_ok=True)
os.makedirs(SAVE_DIR,    exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'edge_maps'),  exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'visuals'),    exist_ok=True)


# ==============================================================
# DEXINED MODEL
# ==============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel,
                              stride=stride, padding=padding, bias=True)
        self.bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class DoubleConvBlock(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = ConvBlock(in_ch,  mid_ch, 3, stride=stride, padding=1)
        self.conv2 = ConvBlock(mid_ch, out_ch, 3, stride=1,      padding=1)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class DexiNedBlock(nn.Module):
    """Dense Extreme Inception Block — 4 parallel scales."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 4
        self.b1 = ConvBlock(in_ch, mid, 1)
        self.b2 = nn.Sequential(ConvBlock(in_ch, mid, 1),
                                 ConvBlock(mid,   mid, 3, padding=1))
        self.b3 = nn.Sequential(ConvBlock(in_ch, mid, 1),
                                 ConvBlock(mid,   mid, 5, padding=2))
        self.b4 = nn.Sequential(ConvBlock(in_ch, mid, 1),
                                 ConvBlock(mid,   mid, 7, padding=3))
        self.fuse = ConvBlock(mid * 4, out_ch, 1)

    def forward(self, x):
        return self.fuse(torch.cat([
            self.b1(x), self.b2(x), self.b3(x), self.b4(x)
        ], dim=1))


class DexiNed(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = DoubleConvBlock(3,   32,  64, stride=2)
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
        b1 = self.block1(x)
        b2 = self.block2(b1)
        b3 = self.block3(b2)
        b4 = self.block4(b3)
        b5 = self.block5(b4)
        b6 = self.block6(b5)

        def up(t): return F.interpolate(t, (H, W),
                                        mode='bilinear',
                                        align_corners=False)
        s1 = up(self.side1(b1))
        s2 = up(self.side2(b2))
        s3 = up(self.side3(b3))
        s4 = up(self.side4(b4))
        s5 = up(self.side5(b5))
        s6 = up(self.side6(b6))

        fused = self.fuse(torch.cat([s1,s2,s3,s4,s5,s6], dim=1))
        sides = [torch.sigmoid(s) for s in [s1,s2,s3,s4,s5,s6]]
        return sides, torch.sigmoid(fused)


# ==============================================================
# LOSS — Weighted BCE (handles class imbalance: few edge pixels)
# ==============================================================

def weighted_bce_loss(pred, target):
    """
    Edge pixels are rare (~5-10% of image).
    Weight positive pixels higher so model doesn't predict all zeros.
    """
    pos = target.sum()
    neg = (1 - target).sum()
    total = pos + neg
    w_pos = neg / (total + 1e-6)   # weight for edge pixels
    w_neg = pos / (total + 1e-6)   # weight for background

    loss = - (w_pos * target * torch.log(pred + 1e-6)
            + w_neg * (1-target) * torch.log(1-pred + 1e-6))
    return loss.mean()


def total_loss(sides, fused, target):
    """Sum losses across all side outputs + fused."""
    loss = 0
    for s in sides:
        loss += weighted_bce_loss(s, target)
    loss += weighted_bce_loss(fused, target)
    return loss / (len(sides) + 1)


# ==============================================================
# DATASET — generates Canny pseudo labels on the fly
# ==============================================================

def load_tif(path):
    """Load 16-bit .tif → normalized float numpy (H, W, 3)."""
    arr = np.array(Image.open(path)).astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr   # H W 3, float [0,1]


def make_canny_label(img_np):
    """
    Generate Canny edge map as pseudo ground truth.
    img_np: H W 3, float [0,1]
    returns: H W, float [0,1]
    """
    gray = (img_np.mean(axis=2) * 255).astype(np.uint8)
    # Gaussian blur first to reduce noise before Canny
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    # Dilate slightly so thin edges don't vanish
    kernel  = np.ones((2, 2), np.uint8)
    edges   = cv2.dilate(edges, kernel, iterations=1)
    return edges.astype(np.float32) / 255.0   # H W, [0,1]


class EdgeDataset(Dataset):
    def __init__(self, img_paths, patch_size=256, augment=True):
        self.paths      = img_paths
        self.patch_size = patch_size
        self.augment    = augment

    def __len__(self):
        return len(self.paths) * 4   # 4 crops per image

    def __getitem__(self, idx):
        path   = self.paths[idx % len(self.paths)]
        img_np = load_tif(path)          # H W 3
        H, W   = img_np.shape[:2]
        ps     = self.patch_size

        # Resize if too small
        if H < ps or W < ps:
            img_np = np.array(
                Image.fromarray((img_np*255).astype(np.uint8)).resize(
                    (max(W, ps), max(H, ps)), Image.BICUBIC
                )
            ).astype(np.float32) / 255.0
            H, W = img_np.shape[:2]

        # Random crop
        top  = np.random.randint(0, H - ps + 1)
        left = np.random.randint(0, W - ps + 1)
        img_patch  = img_np[top:top+ps, left:left+ps, :]

        # Generate Canny pseudo label for this patch
        edge_patch = make_canny_label(img_patch)   # H W

        # Augmentation
        if self.augment:
            if np.random.random() > 0.5:
                img_patch  = np.fliplr(img_patch).copy()
                edge_patch = np.fliplr(edge_patch).copy()
            if np.random.random() > 0.5:
                img_patch  = np.flipud(img_patch).copy()
                edge_patch = np.flipud(edge_patch).copy()

        # To tensors
        img_t  = torch.from_numpy(img_patch.transpose(2,0,1))  # 3 H W
        edge_t = torch.from_numpy(edge_patch).unsqueeze(0)      # 1 H W

        return img_t, edge_t


# ==============================================================
# MAIN — TRAIN
# ==============================================================

def main():
    # 1. Load image paths
    all_paths = sorted([
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    ])
    if len(all_paths) == 0:
        print(f'❌ No images found in {INPUT_DIR}')
        sys.exit(1)

    print(f'✅ Found {len(all_paths)} images')

    # 2. Train/val split
    n_val   = max(1, int(len(all_paths) * VAL_SPLIT))
    n_train = len(all_paths) - n_val
    np.random.shuffle(all_paths)
    train_paths = all_paths[:n_train]
    val_paths   = all_paths[n_train:]
    print(f'   Train: {len(train_paths)} | Val: {len(val_paths)}')

    # 3. Datasets and loaders
    train_ds = EdgeDataset(train_paths, patch_size=PATCH_SIZE, augment=True)
    val_ds   = EdgeDataset(val_paths,   patch_size=PATCH_SIZE, augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=0)

    # 4. Model, optimizer, scheduler
    model     = DexiNed().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'   Model params: {total_params:,}')

    # 5. Training loop
    best_val_loss = float('inf')
    train_losses, val_losses = [], []
    START_EPOCH = 1

    resume_path = os.path.join(SAVE_DIR, 'dexined_best.pth')
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state'])
        START_EPOCH   = ckpt['epoch'] + 1
        best_val_loss = ckpt['val_loss']
        print(f'🔄 Resuming from epoch {ckpt["epoch"]} | Val loss: {best_val_loss:.4f}')
    else:
        print('🚀 Starting fresh...')

    print(f'\n🚀 Training DexiNed for {NUM_EPOCHS} epochs...')
    for epoch in range(START_EPOCH, NUM_EPOCHS + 1):
        t0 = time.time()
        model.train()
        ep_loss = 0.0

        for img, edge in train_loader:
            img, edge = img.to(device), edge.to(device)
            optimizer.zero_grad()
            sides, fused = model(img)
            loss = total_loss(sides, fused, edge)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()

        scheduler.step()
        avg_train = ep_loss / len(train_loader)
        train_losses.append(avg_train)

        # Validation
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for img, edge in val_loader:
                img, edge = img.to(device), edge.to(device)
                sides, fused = model(img)
                v_loss += total_loss(sides, fused, edge).item()
        avg_val = v_loss / len(val_loader)
        val_losses.append(avg_val)

        elapsed = time.time() - t0
        print(f'Epoch [{epoch:>3}/{NUM_EPOCHS}] '
              f'Train: {avg_train:.4f} | '
              f'Val: {avg_val:.4f} | '
              f'LR: {scheduler.get_last_lr()[0]:.2e} | '
              f'{elapsed:.1f}s')

        # Save best
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                'epoch'      : epoch,
                'model_state': model.state_dict(),
                'val_loss'   : best_val_loss
            }, os.path.join(SAVE_DIR, 'dexined_best.pth'))
            print(f'   💾 Best model saved! Val loss: {best_val_loss:.4f}')

    print(f'\n✅ Training complete! Best val loss: {best_val_loss:.4f}')

    # 6. Plot training curves
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label='Train loss', color='royalblue', lw=2)
    plt.plot(val_losses,   label='Val loss',   color='tomato',    lw=2)
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.title('DexiNed Training Curves')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.show()

    # 7. Run inference on all images with best model
    print('\n🔍 Running inference on all images...')
    ckpt = torch.load(os.path.join(SAVE_DIR, 'dexined_best.pth'),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    all_imgs   = sorted([
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    ])

    results = []
    for path in all_imgs:
        fname    = os.path.basename(path)
        stem     = os.path.splitext(fname)[0]
        img_np   = load_tif(path)             # H W 3
        canny_np = make_canny_label(img_np)   # H W

        # Inference
        img_t = torch.from_numpy(
            img_np.transpose(2,0,1)).unsqueeze(0).to(device)

        # Pad to multiple of 8
        _, _, H, W = img_t.shape
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        img_t = F.pad(img_t, (0, pad_w, 0, pad_h), mode='reflect')

        with torch.no_grad():
            _, fused = model(img_t)

        edge_np = fused.squeeze().cpu().numpy()[:H, :W]   # crop padding

        results.append((fname, img_np, canny_np, edge_np))

        # Save edge map
        Image.fromarray((edge_np * 255).astype(np.uint8)).save(
            os.path.join(OUTPUT_DIR, 'edge_maps', f'{stem}_edge.png'))

        # Save visual: input | canny label | dexined output
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img_np);    axes[0].set_title('Blurred Input');    axes[0].axis('off')
        axes[1].imshow(canny_np, cmap='gray'); axes[1].set_title('Canny (pseudo label)'); axes[1].axis('off')
        axes[2].imshow(edge_np,  cmap='gray'); axes[2].set_title('DexiNed Output');        axes[2].axis('off')
        plt.suptitle(fname, fontsize=9, color='gray')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'visuals', f'{stem}_comparison.png'),
                    dpi=120, bbox_inches='tight')
        plt.close()
        print(f'  ✅ {fname}')

    # 8. Summary grid
    n_show = min(6, len(results))
    fig, axes = plt.subplots(n_show, 3, figsize=(15, 5*n_show))
    if n_show == 1: axes = [axes]
    for i, (fname, img_np, canny_np, edge_np) in enumerate(results[:n_show]):
        axes[i][0].imshow(img_np);              axes[i][0].set_title(f'Input: {fname[:25]}'); axes[i][0].axis('off')
        axes[i][1].imshow(canny_np, cmap='gray'); axes[i][1].set_title('Canny label');          axes[i][1].axis('off')
        axes[i][2].imshow(edge_np,  cmap='gray'); axes[i][2].set_title('DexiNed output');       axes[i][2].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'summary_grid.png'), dpi=120, bbox_inches='tight')
    plt.show()

    print(f'\n🎉 All done!')
    print(f'   Edge maps  → {OUTPUT_DIR}/edge_maps/')
    print(f'   Visuals    → {OUTPUT_DIR}/visuals/')
    print(f'   Model      → {SAVE_DIR}/dexined_best.pth')

if __name__ == '__main__':
    main()