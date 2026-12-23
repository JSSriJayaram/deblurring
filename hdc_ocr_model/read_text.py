"""Read the 3 text lines of HDC2021-style images.
Usage:  python read_text.py image1.png [image2.tif ...] [--model crnn|mamba] [--background psf.tif]
"""
import argparse, torch
from pathlib import Path
import ocr_lib as O
ap = argparse.ArgumentParser(); ap.add_argument('images', nargs='+'); ap.add_argument('--model', default='crnn', choices=['crnn', 'mamba']); ap.add_argument('--background')
a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m = O.load(Path(__file__).parent / f'{a.model}_robust.pt', a.model, dev)
for p in a.images: print(f'{p}\t{O.read_file(m, p, a.background)}')
