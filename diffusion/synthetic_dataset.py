"""
On-the-fly synthetic sharp-text generator for diffusion pretraining.

Why: level 4's diffusion model plateaued around PSNR~10-11dB / SSIM~0.26-0.32
after both 60 and 200 epochs on just 40 real pairs -- more epochs on the same
40 images stopped helping (confirmed by an actual run: 200 epochs scored
*worse* PSNR than 60, loss oscillating rather than converging). The limiting
factor is data diversity, not step count. This generator produces a fresh
random synthetic sharp text image on every __getitem__ call (not a fixed
pool that gets repeated), so a pretraining pass sees genuinely novel data
every step -- mirrors render_text_image()/generate_random_text() from
PROJ/LATEST.ipynb so the synthetic domain (narrow-range grayscale printed
text on a near-uniform background) matches the real one closely.

Blurring is deliberately NOT done here -- it happens in the training loop
via the already-fitted ForwardModel (forward_model_level{N}.pt), applied on
GPU right before the loss, so this dataset stays CPU-only/worker-safe and
any level's forward model can reuse the same sharp-image generator.
"""
import random
import string

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw, ImageFont

CHARSET = string.ascii_letters + string.digits + '!@#$%&'

FONT_PATHS = [
    '/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
]

_font_cache = {}


def _load_font(size):
    if size in _font_cache:
        return _font_cache[size]
    font = None
    for fp in FONT_PATHS:
        try:
            font = ImageFont.truetype(fp, size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def render_text_image(img_h, img_w, bg_gray=0.85):
    font_size = max(8, int(img_h * 0.13))
    font = _load_font(font_size)
    img = Image.new('L', (img_w, img_h), int(bg_gray * 255))
    draw = ImageDraw.Draw(img)
    lines = [''.join(random.choices(CHARSET, k=12)) for _ in range(3)]
    bbox_ref = draw.textbbox((0, 0), 'Ag', font=font)
    line_h = (bbox_ref[3] - bbox_ref[1]) + int(font_size * 0.3)
    start_y = (img_h - line_h * len(lines)) // 2
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (img_w - (bbox[2] - bbox[0])) // 2
        draw.text((x, start_y + i * line_h), line, fill=0, font=font)
    arr = np.array(img, dtype=np.float32) / 255.0
    # small amount of sensor-like noise so the sharp target isn't perfectly
    # flat/clean -- matches the mild background texture real captures have
    arr = np.clip(arr + np.random.normal(0, 0.003, arr.shape).astype(np.float32), 0, 1)
    return arr


class SyntheticSharpDataset(Dataset):
    """Yields random sharp text crops at patch_size, scaled to [0,1].
    len() is nominal (sets one "epoch" length for the DataLoader/scheduler);
    every __getitem__ generates a brand-new image, so nothing ever repeats.
    """
    def __init__(self, patch_size=256, n_samples=800):
        self.patch_size = patch_size
        self.n_samples = n_samples

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        img = render_text_image(self.patch_size, self.patch_size)
        return torch.tensor(img, dtype=torch.float32).unsqueeze(0)
