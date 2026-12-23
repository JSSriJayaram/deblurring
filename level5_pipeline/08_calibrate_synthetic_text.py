from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
LEVEL_DIR = BASE_DIR / "raw_data" / "step5"
SPLIT_PATH = BASE_DIR / "results" / "level_05" / "split.json"
OUTPUT_DIR = (
    BASE_DIR / "results" / "level_05" / "synthetic_calibration"
)

# Test smaller fonts. 70 is the original repository setting.
FONT_SIZES_TO_TEST = [30, 35, 40, 45, 50, 55, 70]
FONT_PATH = Path(r"C:\Windows\Fonts\times.ttf")
SEED = 1234


def load_module(filename: str, module_name: str):
    path = BASE_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_hdc_tiff(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image_8bit = image.point(
            lambda value: value / 256.0
        ).convert("L")

        array = np.asarray(image_8bit, dtype=np.float32) / 255.0

    return torch.from_numpy(array).unsqueeze(0)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Font missing: {FONT_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    synthetic = load_module(
        "07_synthetic_text_dataset.py",
        "synthetic_text",
    )

    device = torch.device("cuda")
    forward_model = synthetic.load_best_forward_model(device)

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split = json.load(file)

    # Compare against a real Times validation image.
    real_sample = next(
        sample
        for sample in split["validation"]
        if sample["font"] == "Times"
    )

    real_sharp = load_hdc_tiff(
        LEVEL_DIR / real_sample["sharp"]
    ).unsqueeze(0).to(device)

    real_blurred = load_hdc_tiff(
        LEVEL_DIR / real_sample["blurred"]
    ).unsqueeze(0).to(device)

    # Add these back only for a fair human-readable preview.
    sharp_psf = load_hdc_tiff(
        LEVEL_DIR / "Times" / "CAM01" / "focusStep_5_PSF.tif"
    ).unsqueeze(0).to(device)

    blurred_psf = load_hdc_tiff(
        LEVEL_DIR / "Times" / "CAM02" / "focusStep_5_PSF.tif"
    ).unsqueeze(0).to(device)

    for font_size in FONT_SIZES_TO_TEST:
        synthetic.FONT_SIZE = font_size

        # Same random text for every candidate font size.
        rng = random.Random(SEED)
        sharp_model_domain, text = synthetic.make_sharp_text(
            rng,
            FONT_PATH,
        )

        with torch.no_grad():
            predicted_model_domain = forward_model(
                sharp_model_domain.unsqueeze(0).to(device)
            )

        # Convert model-domain synthetic tensors into raw-camera-like
        # display values by adding the matching PSF backgrounds back.
        synthetic_sharp_display = (
            sharp_model_domain.unsqueeze(0).to(device) + sharp_psf
        ).clamp(0.0, 1.0)

        synthetic_blurred_display = (
            predicted_model_domain + blurred_psf
        ).clamp(0.0, 1.0)

        panels = [
            (
                real_sharp.squeeze().cpu().numpy(),
                f"Real Level-5 sharp\n{real_sample['id']}",
            ),
            (
                real_blurred.squeeze().cpu().numpy(),
                "Real Level-5 CAM02 blur",
            ),
            (
                synthetic_sharp_display.squeeze().cpu().numpy(),
                f"Synthetic sharp\nfont size {font_size}",
            ),
            (
                synthetic_blurred_display.squeeze().cpu().numpy(),
                "Synthetic Level-5 blur",
            ),
        ]

        figure, axes = plt.subplots(1, 4, figsize=(24, 6))

        for axis, (image, title) in zip(axes, panels):
            axis.imshow(
                image,
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                aspect="auto",
            )
            axis.set_title(title)
            axis.axis("off")

        figure.suptitle(
            "Synthetic-text calibration | "
            + " | ".join(text),
            fontsize=14,
        )
        figure.tight_layout()

        output_path = (
            OUTPUT_DIR / f"font_size_{font_size:02d}.png"
        )
        figure.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(figure)

        print(f"Saved: {output_path}")

    print("\nCalibration complete.")
    print(f"Open: {OUTPUT_DIR}")
    print(
        "Choose the candidate whose synthetic blur most closely "
        "resembles the real CAM02 blur."
    )


if __name__ == "__main__":
    main()