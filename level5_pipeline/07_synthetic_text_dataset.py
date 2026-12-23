from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints" / "level_05" / "forward"
HISTORY_PATH = (
    BASE_DIR / "results" / "level_05" / "forward_model"
    / "loss_history.json"
)
OUTPUT_DIR = BASE_DIR / "results" / "level_05" / "synthetic_preview"

IMAGE_WIDTH = 2360
IMAGE_HEIGHT = 1460
BACKGROUND_SIZE = (600, 400)
BACKGROUND_INTENSITY = 220
FONT_SIZE = 70
TEXT_COLOR = 20
NOISE_VARIANCE = 0.001
SEED = 1234

# These exist on your Windows installation.
FONT_PATHS = [
    Path(r"C:\Windows\Fonts\verdana.ttf"),
    Path(r"C:\Windows\Fonts\verdana.ttf"),
    Path(r"C:\Windows\Fonts\times.ttf"),
    Path(r"C:\Windows\Fonts\times.ttf"),
]


# ============================================================
# LOAD THE SAVED EPOCH-5 FORWARD MODEL
# ============================================================

def load_blur_op_class():
    operator_path = BASE_DIR / "04_forward_operator.py"

    spec = importlib.util.spec_from_file_location(
        "forward_operator",
        operator_path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BlurOp


def load_best_forward_model(device: torch.device):
    with HISTORY_PATH.open("r", encoding="utf-8") as file:
        history = json.load(file)

    best = min(history, key=lambda row: row["validation_loss"])
    checkpoint_path = (
        CHECKPOINT_DIR / f"epoch_{best['epoch']:03d}.pt"
    )

    BlurOp = load_blur_op_class()

    model = BlurOp(
        inp_size=IMAGE_WIDTH,
        kernel_size=701,
        rd_params=(0.2, 0.2),
        rd_fac=1e-3,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(
        f"Loaded selected forward model: epoch {best['epoch']} "
        f"(val={best['validation_loss']:.6f})"
    )

    return model


# ============================================================
# REPOSITORY-STYLE SYNTHETIC TEXT
# ============================================================

def make_text(rng: random.Random) -> list[str]:
    characters = (
        3 * string.ascii_letters
        + 2 * string.digits
        + " +!#&()*+-/:;=>?\\^"
    )
    return [
        "".join(rng.choice(characters) for _ in range(10))
        for _ in range(3)
    ]


def make_sharp_text(
    rng: random.Random,
    font_path: Path,
) -> tuple[torch.Tensor, list[str]]:
    """
    Matches the repository recipe:
    - 600 x 400, intensity-220 background
    - three random 10-character lines
    - font size 70, text intensity 20
    - nearest-neighbor resize to 2360 x 1460
    - per-image range remap to [-0.75, 0.0]
    """
    image = Image.new(
        "L",
        BACKGROUND_SIZE,
        color=BACKGROUND_INTENSITY,
    )

    text = make_text(rng)
    font = ImageFont.truetype(str(font_path), FONT_SIZE)
    draw = ImageDraw.Draw(image)

    positions = []

    for index, line in enumerate(text):
        left, top, right, bottom = draw.textbbox(
            (0, 0),
            line,
            font=font,
        )

        text_width = right - left
        text_height = bottom - top

        x = (image.width - text_width) / 2
        y = (image.height - text_height) / 2

        if index == 1:
            y += FONT_SIZE + 5
        elif index == 2:
            y -= FONT_SIZE + 5

        positions.append((x, y))

    # Same displayed-line ordering as released data_generator.py.
    text = [text[2], text[0], text[1]]
    positions = [positions[2], positions[0], positions[1]]

    for line, position in zip(text, positions):
        draw.text(
            position,
            line,
            font=font,
            fill=TEXT_COLOR,
        )

    image = image.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        resample=Image.Resampling.NEAREST,
    )

    array = np.asarray(image, dtype=np.float32) / 255.0
    sharp = torch.from_numpy(array).unsqueeze(0)

    old_min = sharp.min()
    old_max = sharp.max()
    sharp = (
        (sharp - old_min) * (0.75 / (old_max - old_min))
    ) - 0.75

    return sharp.float(), text


# ============================================================
# STREAMING DATASET
# ============================================================

class SyntheticHDCDataset(Dataset):
    """
    A streaming synthetic HDC dataset.

    Every __getitem__ call creates:
      sharp synthetic text
        -> selected Level-5 forward model
        -> relative multiplicative Gaussian noise

    Set num_workers=0 when using this dataset because its forward model
    runs on the CUDA GPU inside __getitem__.
    """

    def __init__(
        self,
        forward_model: torch.nn.Module,
        length: int = 150_000,
        noise_variance: float = NOISE_VARIANCE,
        seed: int = SEED,
        device: torch.device | None = None,
        font_paths: list[Path] | None = None,
    ):
        self.forward_model = forward_model
        self.length = length
        self.noise_variance = noise_variance
        self.seed = seed
        self.device = device or torch.device("cuda")
        self.font_paths = font_paths or FONT_PATHS

        missing = [
            str(path)
            for path in self.font_paths
            if not path.exists()
        ]

        if missing:
            raise FileNotFoundError(
                "Required synthetic font files are missing:\n"
                + "\n".join(missing)
            )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        rng = random.Random(self.seed + index)
        font_path = rng.choice(self.font_paths)

        sharp, text = make_sharp_text(rng, font_path)
        sharp_gpu = sharp.unsqueeze(0).to(self.device)

        with torch.no_grad():
            blurred_clean = self.forward_model(sharp_gpu)

            # Repository formula:
            # noisy = blurred_clean * (1 + Gaussian(0, variance))
            noise = torch.randn_like(blurred_clean)
            noise = noise * math.sqrt(self.noise_variance)
            blurred_noisy = blurred_clean * (1.0 + noise)

        return {
            "blurred": blurred_noisy.squeeze(0).cpu(),
            "sharp": sharp,
            "text": text,
            "font": font_path.name,
            "index": index,
        }


# ============================================================
# PREVIEW
# ============================================================

def save_preview(sample: dict, index: int) -> None:
    sharp = sample["sharp"].squeeze().numpy()
    blurred = sample["blurred"].squeeze().numpy()

    figure, axes = plt.subplots(1, 2, figsize=(16, 5))

    axes[0].imshow(sharp, cmap="gray")
    axes[0].set_title(
        "Synthetic sharp text\n"
        + " | ".join(sample["text"])
    )
    axes[0].axis("off")

    axes[1].imshow(blurred, cmap="gray")
    axes[1].set_title(
        "Synthetic Level-5 blur + relative noise\n"
        f"font: {sample['font']}"
    )
    axes[1].axis("off")

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / f"synthetic_{index:03d}.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preview-count",
        type=int,
        default=4,
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model = load_best_forward_model(device)

    dataset = SyntheticHDCDataset(
        forward_model=model,
        length=150_000,
        noise_variance=NOISE_VARIANCE,
        device=device,
    )

    print(f"Streaming dataset length: {len(dataset)}")
    print(f"Noise variance: {NOISE_VARIANCE}")
    print("Generating preview samples...")

    for index in range(args.preview_count):
        sample = dataset[index]

        print(
            f"Sample {index}: "
            f"sharp={tuple(sample['sharp'].shape)}, "
            f"blurred={tuple(sample['blurred'].shape)}, "
            f"font={sample['font']}"
        )

        save_preview(sample, index)

    print(f"\nPreview images saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()