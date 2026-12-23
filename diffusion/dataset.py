"""
Dataset loader for the diffusion pipeline. Mirrors HDCDataset from
PROJ/LATEST.ipynb (same real-pair naming convention, same quarter-res
decimation of the real .tif pairs, same random patch cropping) so levels
5 and 7 plug in with zero changes once the data lands at:

    DATA_ROOT/level_{N}/blurred/*.tif
    DATA_ROOT/level_{N}/focused/*.tif

Adjust DATA_ROOT to wherever the level-5/7 dataset ends up on the MSI
box (expected under G:\\jayaram, per the existing project layout).
"""
import os
import random
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


class HDCDiffusionDataset(Dataset):
    def __init__(self, data_root, level, patch_size=256, augment=True):
        self.level = level
        self.patch_size = patch_size
        self.augment = augment

        blurred_dir = os.path.join(data_root, f'level_{level}', 'blurred')
        focused_dir = os.path.join(data_root, f'level_{level}', 'focused')

        files = sorted(f for f in os.listdir(blurred_dir) if f.endswith('.tif'))
        self.pairs = [
            (os.path.join(blurred_dir, f), os.path.join(focused_dir, f))
            for f in files
        ]
        if not self.pairs:
            raise FileNotFoundError(
                f"No .tif pairs found under {blurred_dir} -- "
                f"check DATA_ROOT / level_{level} folder names."
            )

    def __len__(self):
        return len(self.pairs)

    def _load(self, bp, sp):
        b = tifffile.imread(bp).astype(np.float32) / 65535.0
        s = tifffile.imread(sp).astype(np.float32) / 65535.0
        return b[::4, ::4], s[::4, ::4]

    def _crop(self, b, s):
        h, w = b.shape[:2]
        ps = self.patch_size
        if h < ps or w < ps:
            pad_h, pad_w = max(0, ps - h), max(0, ps - w)
            b = np.pad(b, ((0, pad_h), (0, pad_w)), mode='reflect')
            s = np.pad(s, ((0, pad_h), (0, pad_w)), mode='reflect')
            h, w = b.shape[:2]
        y = random.randint(0, h - ps)
        x = random.randint(0, w - ps)
        return b[y:y + ps, x:x + ps], s[y:y + ps, x:x + ps]

    def __getitem__(self, idx):
        bp, sp = self.pairs[idx]
        b, s = self._load(bp, sp)
        b, s = self._crop(b, s)

        if self.augment and random.random() < 0.5:
            b, s = np.fliplr(b).copy(), np.fliplr(s).copy()
        if self.augment and random.random() < 0.5:
            b, s = np.flipud(b).copy(), np.flipud(s).copy()

        b = torch.tensor(b, dtype=torch.float32).unsqueeze(0)
        s = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        # both stay in [0, 1] -- matches forward_model.py and the clamping
        # used throughout gaussian_diffusion.py's sampling loop
        return b, s
