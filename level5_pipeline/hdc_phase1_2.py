from __future__ import annotations

import argparse
import math
import os
import random
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset, Subset


BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR / "steps_5_to_9"
SHARP_DIR = ROOT / "CAM01_focused"
BLUR_DIR = ROOT / "CAM02_blurred"
RESULTS_DIR = BASE_DIR / "results"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULTS_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)

FONTS = ("verdanaRef", "timesR")
STEPS = (5, 6, 7, 8, 9)
SEED = 0

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_junk(path: os.PathLike | str) -> bool:
    return Path(path).name.startswith("._")


def configure_tesseract():
    try:
        import pytesseract
    except Exception:
        return None

    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return candidate
    return None


def _sample_paths(step: int, font: str, base_dir: Path) -> List[Path]:
    pattern = f"focusStep_{step}_{font}_size_30_sample_*.tif"
    return sorted(p for p in (base_dir / f"step{step}").glob(pattern) if not is_junk(p))


def list_samples(step: int, font: str) -> List[Dict[str, Path]]:
    sharp_paths = _sample_paths(step, font, SHARP_DIR)
    samples = []
    for sharp_path in sharp_paths:
        fname = sharp_path.name
        blur_path = BLUR_DIR / f"step{step}" / fname
        txt_path = sharp_path.with_suffix(".txt")
        missing = [p for p in (blur_path, txt_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing counterpart(s) for {fname}: {missing}")
        samples.append({
            "id": fname,
            "sharp": sharp_path,
            "blurred": blur_path,
            "transcript": txt_path,
        })
    return samples


def list_calibration(step: int) -> Dict[str, Path]:
    cal: Dict[str, Path] = {}
    for base in (BLUR_DIR, SHARP_DIR):
        step_dir = base / f"step{step}"
        if not step_dir.exists():
            continue
        for name in ("PSF.tif", "LSF_X.tif", "LSF_Y.tif"):
            candidate = step_dir / f"focusStep_{step}_{name}"
            if candidate.exists():
                cal[name] = candidate
    return cal


def _load_gray(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path), dtype=np.float32)
    if arr.max() > 255:
        arr /= 65535.0 if arr.max() > 1024 else arr.max()
    else:
        arr /= 255.0
    return arr


def _tensor_from_image(path: Path) -> torch.Tensor:
    return torch.from_numpy(_load_gray(path)).unsqueeze(0)


class HDCPairDataset(Dataset):
    def __init__(self, step: int, fonts: Sequence[str] = FONTS):
        self.step = step
        self.samples: List[Dict[str, Path]] = []
        for font in fonts:
            self.samples.extend(list_samples(step, font))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        return {
            "sharp": _tensor_from_image(sample["sharp"]),
            "blurred": _tensor_from_image(sample["blurred"]),
            "id": sample["id"],
        }


class RadialDistortion(nn.Module):
    def __init__(self, init_k=(0.0, 0.0, 0.0)):
        super().__init__()
        self.k = nn.Parameter(torch.tensor(init_k, dtype=torch.float32))

    def _distorted_grid(self, H: int, W: int, device: torch.device):
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing="ij",
        )
        r2 = xs.square() + ys.square()
        k1, k2, k3 = self.k
        factor = 1 + k1 * r2 + k2 * r2.square() + k3 * r2.square() * r2
        grid = torch.stack([xs * factor, ys * factor], dim=-1)
        return grid.unsqueeze(0)

    def forward(self, x: torch.Tensor, invert: bool = False) -> torch.Tensor:
        B, C, H, W = x.shape
        base = torch.stack(
            torch.meshgrid(
                torch.linspace(-1, 1, H, device=x.device),
                torch.linspace(-1, 1, W, device=x.device),
                indexing="ij",
            )[::-1],
            dim=-1,
        ).unsqueeze(0).expand(B, -1, -1, -1)
        grid = self._distorted_grid(H, W, x.device).expand(B, -1, -1, -1)
        if invert:
            grid = 2 * base - grid
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


class BlurKernel(nn.Module):
    def __init__(self, size: int = 701):
        super().__init__()
        self.size = size
        self.raw_kernel = nn.Parameter(self._gaussian_init(size, sigma=size / 20))

    @staticmethod
    def _gaussian_init(size: int, sigma: float):
        ax = torch.arange(size) - size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        g = torch.exp(-(xx.square() + yy.square()) / (2 * sigma**2))
        return torch.log(g / g.sum() + 1e-8)

    def kernel(self) -> torch.Tensor:
        return self.raw_kernel.flatten().softmax(dim=0).view(self.size, self.size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        k = self.kernel()
        pad_h, pad_w = H + self.size - 1, W + self.size - 1
        X = torch.fft.rfft2(x, s=(pad_h, pad_w))
        K = torch.fft.rfft2(k, s=(pad_h, pad_w)).unsqueeze(0).unsqueeze(0)
        out = torch.fft.irfft2(X * K, s=(pad_h, pad_w))
        off = self.size // 2
        return out[:, :, off : off + H, off : off + W]


class ForwardModel(nn.Module):
    def __init__(self, kernel_size: int = 701):
        super().__init__()
        self.distortion = RadialDistortion()
        self.blur = BlurKernel(kernel_size)

    def forward(self, sharp: torch.Tensor) -> torch.Tensor:
        return self.blur(self.distortion(sharp))


def _center_crop_to_match(a: torch.Tensor, b: torch.Tensor):
    H = min(a.shape[-2], b.shape[-2])
    W = min(a.shape[-1], b.shape[-1])

    def crop(t: torch.Tensor):
        h, w = t.shape[-2], t.shape[-1]
        top = (h - H) // 2
        left = (w - W) // 2
        return t[..., top : top + H, left : left + W]

    return crop(a), crop(b)


def fit_forward_model(
    step: int,
    epochs: int = 40,
    lr: float = 1e-2,
    kernel_size: int = 701,
    batch_size: int = 2,
    max_train_samples: int | None = None,
    val_frac: float = 0.25,
    log_every: int = 5,
):
    ds = HDCPairDataset(step)
    indices = list(range(len(ds)))
    random.Random(SEED + step).shuffle(indices)

    if max_train_samples is not None:
        indices = indices[:max_train_samples]

    n_val = max(2, int(len(indices) * val_frac))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_loader = DataLoader(Subset(ds, train_idx), batch_size=batch_size, shuffle=True)
    model = ForwardModel(kernel_size=kernel_size).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history: List[float] = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        seen = 0
        for batch in train_loader:
            sharp = batch["sharp"].to(DEVICE)
            blurred = batch["blurred"].to(DEVICE)
            pred = model(sharp)
            if pred.shape != blurred.shape:
                pred, blurred = _center_crop_to_match(pred, blurred)
            loss = F.mse_loss(pred, blurred)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * sharp.size(0)
            seen += sharp.size(0)
        epoch_loss = epoch_loss / max(1, seen)
        history.append(epoch_loss)
        if epoch % log_every == 0 or epoch == epochs - 1:
            k = model.distortion.k.detach().cpu().numpy()
            print(f"[step {step}] epoch {epoch:03d} mse={epoch_loss:.6e} k={k}")

    model.eval()
    val_losses = []
    with torch.no_grad():
        for i in val_idx:
            sample = ds[i]
            sharp = sample["sharp"].unsqueeze(0).to(DEVICE)
            blurred = sample["blurred"].unsqueeze(0).to(DEVICE)
            pred = model(sharp)
            if pred.shape != blurred.shape:
                pred, blurred = _center_crop_to_match(pred, blurred)
            val_losses.append(F.mse_loss(pred, blurred).item())

    return model, history, float(history[-1]), float(np.mean(val_losses)), val_losses, val_idx, train_idx


def load_calibration_image(step: int, name: str) -> np.ndarray:
    cal = list_calibration(step)
    if name not in cal:
        raise FileNotFoundError(f"{name} not found for step {step}")
    return _load_gray(cal[name])


def crop_and_normalize_psf(step: int, kernel_size: int) -> np.ndarray:
    psf = load_calibration_image(step, "PSF.tif")
    H, W = psf.shape
    half = kernel_size // 2
    cy, cx = H // 2, W // 2
    crop = psf[cy - half : cy + half + 1, cx - half : cx + half + 1].copy()
    crop = crop - crop.min()
    crop /= crop.max() + 1e-12
    return crop


def kernel_metrics(kernel: np.ndarray) -> Dict[str, float]:
    kernel = np.maximum(kernel, 0.0)
    kernel = kernel / (kernel.sum() + 1e-12)
    yy, xx = np.indices(kernel.shape)
    cy = (yy * kernel).sum()
    cx = (xx * kernel).sum()
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    std = math.sqrt(float((r2 * kernel).sum()))
    return {
        "peak": float(kernel.max()),
        "mass": float(kernel.sum()),
        "center_y": float(cy),
        "center_x": float(cx),
        "radial_std": float(std),
    }


def _save_image(path: Path, arr: np.ndarray, cmap: str = "gray", title: str | None = None):
    fig = plt.figure(figsize=(6, 6))
    plt.imshow(arr, cmap=cmap)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def visualize_fitted_kernel(model: ForwardModel, step: int, kernel_size: int = 701, crop: int = 61, prefix: str = ""):
    k = model.blur.kernel().detach().cpu().numpy()
    center = k.shape[0] // 2
    half = crop // 2
    k_crop = k[center - half : center + half + 1, center - half : center + half + 1]
    psf_crop = crop_and_normalize_psf(step, kernel_size)
    psf_center = psf_crop[
        kernel_size // 2 - half : kernel_size // 2 + half + 1,
        kernel_size // 2 - half : kernel_size // 2 + half + 1,
    ]
    k_vis = (k_crop - k_crop.min()) / (k_crop.max() - k_crop.min() + 1e-12)
    psf_vis = (psf_center - psf_center.min()) / (psf_center.max() - psf_center.min() + 1e-12)
    corr = float(np.corrcoef(k_vis.ravel(), psf_vis.ravel())[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(k_vis, cmap="inferno")
    axes[0].set_title(f"Fitted kernel crop {crop}x{crop}")
    axes[1].imshow(psf_vis, cmap="inferno")
    axes[1].set_title(f"PSF crop {crop}x{crop}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out = RESULTS_DIR / f"{prefix}step{step}_kernel_vs_psf.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "kernel_png": out,
        "kernel_metrics": kernel_metrics(k),
        "psf_metrics": {
            "peak": float(psf_crop.max()),
            "mean": float(psf_crop.mean()),
            "std": float(psf_crop.std()),
            "radial_std": kernel_metrics(psf_crop)["radial_std"],
            "corr": corr,
        },
    }


def precise_reconstruction_report(
    model: ForwardModel,
    ds: HDCPairDataset,
    sample_idx: int,
    step: int,
    label: str,
    prefix: str = "",
):
    sample = ds[sample_idx]
    sharp = sample["sharp"].unsqueeze(0).to(DEVICE)
    blurred = sample["blurred"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model(sharp)
        if pred.shape != blurred.shape:
            pred, blurred = _center_crop_to_match(pred, blurred)
        mse = F.mse_loss(pred, blurred).item()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(sharp[0, 0].cpu(), cmap="gray")
    axes[0].set_title("sharp")
    axes[1].imshow(pred[0, 0].cpu(), cmap="gray")
    axes[1].set_title("forward_model(sharp)")
    axes[2].imshow(blurred[0, 0].cpu(), cmap="gray")
    axes[2].set_title("real blurred")
    diff = (pred[0, 0] - blurred[0, 0]).abs().cpu()
    axes[3].imshow(diff, cmap="inferno")
    axes[3].set_title(f"|diff| max={diff.max():.4f}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{label} step {step} mse={mse:.3e}")
    fig.tight_layout()
    out = RESULTS_DIR / f"{prefix}step{step}_{label}_reconstruction.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"mse": mse, "png": out}


def audit_step(step: int):
    print(f"\n=== Auditing step {step} ===")
    total = 0
    for font in FONTS:
        samples = list_samples(step, font)
        total += len(samples)
        print(f"{font}: {len(samples)} sample triplets")
    cal = list_calibration(step)
    print(f"Calibration files: {sorted(cal.keys())}")
    return total


def validate_forward_model(
    steps: Sequence[int] = (5, 9),
    epochs: int = 40,
    max_train_samples: int | None = 24,
    kernel_size: int = 701,
):
    results = []
    report_lines = [
        "# Forward Model Validation",
        "",
        f"- Device: {DEVICE}",
        f"- CUDA available: {torch.cuda.is_available()}",
        f"- Kernel size: {kernel_size}",
        f"- Epochs: {epochs}",
        f"- Max train samples per step: {max_train_samples}",
        "",
    ]
    for step in steps:
        model, history, train_mse, val_mse, val_losses, val_idx, train_idx = fit_forward_model(
            step=step,
            epochs=epochs,
            kernel_size=kernel_size,
            max_train_samples=max_train_samples,
        )
        fit_png = visualize_fitted_kernel(model, step, kernel_size=kernel_size, prefix="")
        full_ds = HDCPairDataset(step)
        train_report = precise_reconstruction_report(model, full_ds, train_idx[0], step, "train", prefix="")
        val_report = precise_reconstruction_report(model, full_ds, val_idx[0], step, "val", prefix="")

        train_val_gap = val_mse / max(train_mse, 1e-12)
        results.append({
            "step": step,
            "model": model,
            "history": history,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "val_losses": val_losses,
            "val_idx": val_idx,
            "train_idx": train_idx,
            "kernel_png": fit_png["kernel_png"],
            "train_png": train_report["png"],
            "val_png": val_report["png"],
        })
        report_lines.extend([
            f"## Step {step}",
            f"- Final train MSE: {train_mse:.6e}",
            f"- Held-out val MSE: {val_mse:.6e}",
            f"- Val/train ratio: {train_val_gap:.3f}",
            f"- Kernel peak: {fit_png['kernel_metrics']['peak']:.6f}",
            f"- Kernel radial std: {fit_png['kernel_metrics']['radial_std']:.3f}",
            f"- PSF radial std: {fit_png['psf_metrics']['radial_std']:.3f}",
            f"- Kernel vs PSF figure: {fit_png['kernel_png'].name}",
            f"- Train reconstruction figure: {train_report['png'].name}",
            f"- Val reconstruction figure: {val_report['png'].name}",
            "",
        ])

    out = RESULTS_DIR / "forward_model_validation.md"
    out.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {out}")
    return out, results


class SyntheticHDCDataset(Dataset):
    def __init__(
        self,
        forward_model: ForwardModel,
        img_size: Tuple[int, int] = (200, 800),
        length: int = 5000,
        text_frac: float = 0.7,
        font_path: str | None = None,
    ):
        self.forward_model = forward_model.eval().to(DEVICE)
        for p in self.forward_model.parameters():
            p.requires_grad_(False)
        self.img_size = img_size
        self.length = length
        self.text_frac = text_frac
        self.font_path = font_path

    def __len__(self):
        return self.length

    def _random_text_image(self):
        H, W = self.img_size
        img = Image.new("L", (W, H), color=random.randint(200, 255))
        draw = ImageDraw.Draw(img)
        text = "".join(random.choices(string.ascii_letters + string.digits + "   ", k=random.randint(10, 40)))
        try:
            font = ImageFont.truetype(self.font_path, random.randint(18, 34)) if self.font_path else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        x = random.randint(0, max(1, W // 4))
        y = random.randint(0, max(1, H // 2))
        draw.text((x, y), text, fill=random.randint(0, 60), font=font)
        return img

    def _random_scene_image(self):
        H, W = self.img_size
        noise = torch.randn(1, 1, H, W)
        smoothed = F.avg_pool2d(F.pad(noise, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
        arr = smoothed[0, 0].numpy()
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
        draw = ImageDraw.Draw(img)
        for _ in range(random.randint(1, 5)):
            shape_fn = random.choice([draw.line, draw.ellipse, draw.rectangle])
            x0, x1 = sorted((random.randint(0, W - 1), random.randint(0, W - 1)))
            y0, y1 = sorted((random.randint(0, H - 1), random.randint(0, H - 1)))
            shape_fn([x0, y0, x1, y1], fill=random.randint(0, 255))
        return img

    def __getitem__(self, idx: int):
        img = self._random_text_image() if random.random() < self.text_frac else self._random_scene_image()
        sharp = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).unsqueeze(0)
        with torch.no_grad():
            blurred = self.forward_model(sharp.unsqueeze(0).to(DEVICE)).squeeze(0).cpu()
        return {"sharp": sharp, "blurred": blurred}


def preview_synthetic(
    forward_model: ForwardModel,
    step: int,
    n: int = 4,
    font_path: str | None = None,
    dataset_length: int = 5000,
):
    ds = SyntheticHDCDataset(forward_model, length=dataset_length, font_path=font_path)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    for i in range(n):
        sample = ds[i]
        axes[0, i].imshow(sample["sharp"][0], cmap="gray")
        axes[0, i].set_title("synthetic sharp")
        axes[1, i].imshow(sample["blurred"][0], cmap="gray")
        axes[1, i].set_title("synthetic blurred")
        for ax in axes[:, i]:
            ax.axis("off")
    fig.tight_layout()
    out = RESULTS_DIR / f"step{step}_synthetic_preview.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out} from synthetic length={dataset_length}")
    return out


def materialize_synthetic(
    forward_model: ForwardModel,
    step: int,
    count: int = 5000,
    shard_size: int = 500,
    font_path: str | None = None,
):
    out_dir = RESULTS_DIR / f"synthetic_step{step}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = SyntheticHDCDataset(forward_model, length=count, font_path=font_path)
    written = 0
    shard_paths = []
    for start in range(0, count, shard_size):
        stop = min(start + shard_size, count)
        sharp = []
        blurred = []
        for i in range(start, stop):
            sample = ds[i]
            sharp.append(np.rint(sample["sharp"][0].numpy() * 255.0).clip(0, 255).astype(np.uint8))
            blurred.append(np.rint(sample["blurred"][0].numpy() * 255.0).clip(0, 255).astype(np.uint8))
        shard_path = out_dir / f"shard_{start:05d}_{stop - 1:05d}.npz"
        np.savez_compressed(shard_path, sharp=np.stack(sharp), blurred=np.stack(blurred))
        shard_paths.append(shard_path.name)
        written += stop - start
        print(f"[step {step}] materialized {written}/{count}")
    manifest = out_dir / "manifest.txt"
    manifest.write_text(
        f"step={step}\ncount={written}\nimage_size={ds.img_size}\n"
        f"shard_size={shard_size}\nshards={len(shard_paths)}\n" + "\n".join(shard_paths) + "\n",
        encoding="ascii",
    )
    print(f"Wrote {manifest}")
    return manifest


def default_font_paths() -> Tuple[str | None, str | None]:
    verdana = Path(r"C:\Windows\Fonts\verdana.ttf")
    times = Path(r"C:\Windows\Fonts\times.ttf")
    return (str(verdana) if verdana.exists() else None, str(times) if times.exists() else None)


def run_first_task(steps: Sequence[int], epochs: int, max_train_samples: int | None, kernel_size: int, preview_n: int, materialize: bool, synthetic_count: int):
    print(f"Device: {DEVICE}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    configure_tesseract()
    for step in steps:
        audit_step(step)

    validation_report, results = validate_forward_model(
        steps=steps,
        epochs=epochs,
        max_train_samples=max_train_samples,
        kernel_size=kernel_size,
    )

    verdana_font, times_font = default_font_paths()
    for result in results:
        preview_synthetic(
            result["model"],
            step=result["step"],
            n=preview_n,
            font_path=verdana_font or times_font,
            dataset_length=5000,
        )
        if materialize:
            materialize_synthetic(
                result["model"],
                step=result["step"],
                count=synthetic_count,
                font_path=verdana_font or times_font,
            )

    return validation_report


def main():
    parser = argparse.ArgumentParser(description="HDC2021 phase 1/2 validation and synthetic data tooling")
    sub = parser.add_subparsers(dest="cmd", required=True)

    audit = sub.add_parser("audit")
    audit.add_argument("--step", type=int, action="append", help="Step to audit. Defaults to all steps.")

    validate = sub.add_parser("validate")
    validate.add_argument("--step", type=int, action="append", help="Step to validate. Defaults to 5 and 9.")
    validate.add_argument("--epochs", type=int, default=40)
    validate.add_argument("--max-train-samples", type=int, default=24)
    validate.add_argument("--kernel-size", type=int, default=701)

    preview = sub.add_parser("preview")
    preview.add_argument("--step", type=int, default=5)
    preview.add_argument("--n", type=int, default=4)
    preview.add_argument("--kernel-size", type=int, default=701)

    first = sub.add_parser("first-task")
    first.add_argument("--step", type=int, action="append", help="Steps to process. Defaults to 5 and 9.")
    first.add_argument("--epochs", type=int, default=40)
    first.add_argument("--max-train-samples", type=int, default=24)
    first.add_argument("--kernel-size", type=int, default=701)
    first.add_argument("--preview-n", type=int, default=4)
    first.add_argument("--materialize", action="store_true", help="Save synthetic sharp/blurred image shards")
    first.add_argument("--synthetic-count", type=int, default=5000)

    args = parser.parse_args()

    if args.cmd == "audit":
        steps = args.step or list(STEPS)
        for step in steps:
            audit_step(step)
        return

    if args.cmd == "validate":
        steps = args.step or [5, 9]
        validate_forward_model(
            steps=steps,
            epochs=args.epochs,
            max_train_samples=args.max_train_samples,
            kernel_size=args.kernel_size,
        )
        return

    if args.cmd == "preview":
        verdana_font, times_font = default_font_paths()
        ds_model = ForwardModel(kernel_size=args.kernel_size).to(DEVICE)
        preview_synthetic(ds_model, step=args.step, n=args.n, font_path=verdana_font or times_font)
        return

    if args.cmd == "first-task":
        steps = args.step or [5, 9]
        run_first_task(
            steps=steps,
            epochs=args.epochs,
            max_train_samples=args.max_train_samples,
            kernel_size=args.kernel_size,
            preview_n=args.preview_n,
            materialize=args.materialize,
            synthetic_count=args.synthetic_count,
        )


if __name__ == "__main__":
    main()
