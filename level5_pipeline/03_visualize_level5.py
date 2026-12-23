from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "raw_data" / "step5"
SPLIT_PATH = BASE_DIR / "results" / "level_05" / "split.json"
OUTPUT_DIR = BASE_DIR / "results" / "level_05" / "raw_visualization"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# REPOSITORY-COMPATIBLE TIFF LOADING
# ============================================================

def load_hdc_tiff(path: Path) -> torch.Tensor:
    """
    Reproduces the released repository's loading behavior:

    ToTensor()(file.point(lambda i: i * (1 / 256)).convert("L"))

    HDC TIFF files are uint16. Dividing by 256 first converts their
    meaningful 16-bit range into an 8-bit grayscale image, then the
    tensor becomes float32 in [0, 1].
    """
    with Image.open(path) as image:
        image_8bit = image.point(
            lambda value: value * (1.0 / 256.0)
        ).convert("L")

        array = np.asarray(image_8bit, dtype=np.float32) / 255.0

    return torch.from_numpy(array).unsqueeze(0)


def raw_tiff_info(path: Path) -> dict:
    with Image.open(path) as image:
        array = np.asarray(image)

        return {
            "file": str(path),
            "size_wh": image.size,
            "mode": image.mode,
            "dtype": str(array.dtype),
            "raw_min": float(array.min()),
            "raw_max": float(array.max()),
        }


def tensor_stats(name: str, tensor: torch.Tensor) -> None:
    print(
        f"{name}: shape={tuple(tensor.shape)}, "
        f"dtype={tensor.dtype}, "
        f"min={tensor.min().item():.6f}, "
        f"max={tensor.max().item():.6f}, "
        f"mean={tensor.mean().item():.6f}"
    )


def save_pair_figure(
    title: str,
    sharp: torch.Tensor,
    blurred: torch.Tensor,
    output_path: Path,
) -> None:
    sharp_np = sharp.squeeze().numpy()
    blurred_np = blurred.squeeze().numpy()
    difference_np = np.abs(sharp_np - blurred_np)

    figure, axes = plt.subplots(1, 3, figsize=(22, 7))

    panels = [
        (sharp_np, "CAM01: sharp/reference", "gray", 0.0, 1.0),
        (blurred_np, "CAM02: blurred measurement", "gray", 0.0, 1.0),
        (
            difference_np,
            "|CAM01 − CAM02|",
            "magma",
            0.0,
            float(np.percentile(difference_np, 99.5)),
        ),
    ]

    for axis, (image, panel_title, cmap, vmin, vmax) in zip(
        axes, panels
    ):
        shown = axis.imshow(
            image,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )
        axis.set_title(panel_title)
        axis.axis("off")
        figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)

    figure.suptitle(title, fontsize=16)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved: {output_path}")


def load_calibration_pair(font: str, calibration_name: str):
    cam01 = (
        DATA_ROOT / font / "CAM01"
        / f"focusStep_5_{calibration_name}.tif"
    )
    cam02 = (
        DATA_ROOT / font / "CAM02"
        / f"focusStep_5_{calibration_name}.tif"
    )

    if not cam01.exists() or not cam02.exists():
        raise FileNotFoundError(
            f"Missing calibration pair:\n  {cam01}\n  {cam02}"
        )

    return load_hdc_tiff(cam01), load_hdc_tiff(cam02)


def find_first_sample(samples: list[dict], font: str) -> dict:
    for sample in samples:
        if sample["font"] == font:
            return sample
    raise RuntimeError(f"No {font} sample exists in split.json.")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this virtual environment. "
            "Install the CUDA-enabled PyTorch build before continuing."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            2,
        ),
        "GB",
    )

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"split.json is missing: {SPLIT_PATH}\n"
            "Run 02_make_level5_split.py first."
        )

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split = json.load(file)

    # Use one training sample from each font.
    samples = split["train"]

    print("\n================ TEXT SAMPLES ================\n")

    for font in ("Times", "Verdana"):
        sample = find_first_sample(samples, font)

        sharp_path = DATA_ROOT / sample["sharp"]
        blurred_path = DATA_ROOT / sample["blurred"]

        sharp = load_hdc_tiff(sharp_path)
        blurred = load_hdc_tiff(blurred_path)

        print(f"{font}: {sample['id']}")
        print("Raw CAM01:", raw_tiff_info(sharp_path))
        print("Raw CAM02:", raw_tiff_info(blurred_path))
        tensor_stats("Repository-normalized CAM01", sharp)
        tensor_stats("Repository-normalized CAM02", blurred)

        save_pair_figure(
            title=f"Level 5 — {font} — {sample['id']}",
            sharp=sharp,
            blurred=blurred,
            output_path=OUTPUT_DIR / f"{font.lower()}_example.png",
        )

        print()

    print("================ CALIBRATION SAMPLES ================\n")

    # The repository's PSFDataset reads calibration from Times.
    # We show Times calibration here; later we use it exactly as needed.
    for calibration_name in ("LSF_X", "LSF_Y", "PSF"):
        sharp, blurred = load_calibration_pair(
            font="Times",
            calibration_name=calibration_name,
        )

        tensor_stats(f"{calibration_name} CAM01", sharp)
        tensor_stats(f"{calibration_name} CAM02", blurred)

        save_pair_figure(
            title=f"Level 5 calibration — {calibration_name}",
            sharp=sharp,
            blurred=blurred,
            output_path=OUTPUT_DIR / f"times_{calibration_name}.png",
        )

    print("\nRAW VISUALIZATION COMPLETE")
    print(f"Open this folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()