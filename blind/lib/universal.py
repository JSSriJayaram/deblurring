"""Load and run the general document-deblurring network (definitions shared with k_universal/universal.py)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
_s = (Path(__file__).resolve().parents[1] / 'k_universal' / 'universal.py').read_text()
def _grab(a, b): i = _s.index(a); return _s[i:_s.index(b, i)]
exec(_grab('def disk_kernel(', 'def degrade(')); exec(_grab('class CB(', 'net = UNet()'))
def load(path, dev='cpu'):
    n = UNet(); n.load_state_dict(torch.load(path, map_location='cpu')); return n.to(dev).eval()
@torch.no_grad()
def restore(net, y, r):
    inp, med = net_input(y, r); return (net(inp) + med).clamp(0, 1)
