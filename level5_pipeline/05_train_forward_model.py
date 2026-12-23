from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


# ============================================================
# CONFIGURATION — released repository baseline
# ============================================================

SEED = 1234

FORWARD_EPOCHS = 100
BATCH_SIZE = 1
LEARNING_RATE = 2e-6
ADAM_EPS = 1e-5
KERNEL_SIZE = 701

SAVE_EVERY_EPOCHS = 1
PLOT_EVERY_EPOCHS = 5
NUM_WORKERS = 0

BASE_DIR = Path(__file__).resolve().parent
LEVEL_DIR = BASE_DIR / "raw_data" / "step5"
SPLIT_PATH = BASE_DIR / "results" / "level_05" / "split.json"

CHECKPOINT_DIR = BASE_DIR / "checkpoints" / "level_05" / "forward"
RESULTS_DIR = BASE_DIR / "results" / "level_05" / "forward_model"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD 04_forward_operator.py
# File names start with a number, so normal Python import cannot be used.
# ============================================================

def load_forward_operator():
    module_path = BASE_DIR / "04_forward_operator.py"

    if not module_path.exists():
        raise FileNotFoundError(
            f"Missing forward operator file: {module_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "forward_operator",
        module_path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BlurOp


BlurOp = load_forward_operator()


# ============================================================
# REPOSITORY-COMPATIBLE TIFF LOADING
# ============================================================

def load_hdc_tiff(path: Path) -> torch.Tensor:
    """
    Reproduces:
    ToTensor()(file.point(lambda i: i * (1 / 256)).convert("L"))
    """
    with Image.open(path) as image:
        image_8bit = image.point(
            lambda value: value * (1.0 / 256.0)
        ).convert("L")

        array = np.asarray(image_8bit, dtype=np.float32) / 255.0

    return torch.from_numpy(array).unsqueeze(0)


def load_times_psf_background() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact repository behavior:

    PSFDataset(step)[2] loads Times/PSF.
    HDC_Dataset_BlurOp2 then subtracts:
      CAM02 PSF from blurred text input
      CAM01 PSF from sharp text target

    Returned order:
      blurred_background, sharp_background
    """
    sharp_path = (
        LEVEL_DIR / "Times" / "CAM01" / "focusStep_5_PSF.tif"
    )
    blurred_path = (
        LEVEL_DIR / "Times" / "CAM02" / "focusStep_5_PSF.tif"
    )

    if not sharp_path.exists() or not blurred_path.exists():
        raise FileNotFoundError(
            "Times PSF calibration files are required for the "
            "official repository-style background shift."
        )

    return load_hdc_tiff(blurred_path), load_hdc_tiff(sharp_path)


# ============================================================
# DATASET
# ============================================================

class ShiftedHDCDataset(Dataset):
    """
    Uses real Level-5 HDC text pairs.

    CAM02 blurred image is the forward-model target.
    CAM01 sharp image is the forward-model input.

    Each image has the corresponding Times PSF calibration subtracted,
    matching HDC_Dataset_BlurOp2(... shifted=True) from the repository.
    """

    def __init__(self, samples: list[dict]):
        self.samples = samples
        self.blurred_background, self.sharp_background = (
            load_times_psf_background()
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]

        sharp = load_hdc_tiff(LEVEL_DIR / sample["sharp"])
        blurred = load_hdc_tiff(LEVEL_DIR / sample["blurred"])

        # Exact conceptual equivalent of Shift(psf_shift(step)).
        sharp = sharp - self.sharp_background
        blurred = blurred - self.blurred_background

        return {
            "sharp": sharp,
            "blurred": blurred,
            "id": sample["id"],
            "font": sample["font"],
        }


# ============================================================
# METRICS, PLOTS, AND CHECKPOINTS
# ============================================================

def forward_loss(prediction: torch.Tensor, target: torch.Tensor):
    """
    Exact released baseline:
      1e-4 * sum((prediction - target)^2) / batch_size
    """
    return 1e-4 * (prediction - target).square().sum() / prediction.shape[0]


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()

    losses = []
    last_batch = None

    for batch in loader:
        sharp = batch["sharp"].to(device, non_blocking=True)
        blurred = batch["blurred"].to(device, non_blocking=True)

        prediction = model(sharp)
        loss = forward_loss(prediction, blurred)

        losses.append(float(loss.detach().cpu()))
        last_batch = {
            "sharp": sharp.detach().cpu(),
            "blurred": blurred.detach().cpu(),
            "prediction": prediction.detach().cpu(),
            "id": batch["id"][0],
        }

    return float(np.mean(losses)), last_batch


def save_loss_plot(history: list[dict]) -> None:
    if not history:
        return

    epochs = [item["epoch"] for item in history]
    train_losses = [item["train_loss"] for item in history]
    validation_losses = [item["validation_loss"] for item in history]

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(epochs, train_losses, label="train")
    axis.plot(epochs, validation_losses, label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Forward-model loss")
    axis.set_title("Level 5 forward-model loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    figure.savefig(
        RESULTS_DIR / "loss_history.png",
        dpi=180,
    )
    plt.close(figure)


def save_kernel_plot(model: BlurOp, epoch: int) -> None:
    kernel = model.conv2d.weight.detach().cpu().squeeze().numpy()
    center = KERNEL_SIZE // 2
    crop_radius = 100

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    full = axes[0].imshow(kernel, cmap="magma")
    axes[0].set_title(f"Learned kernel — epoch {epoch}")
    axes[0].axis("off")
    figure.colorbar(full, ax=axes[0], fraction=0.046)

    center_crop = kernel[
        center - crop_radius : center + crop_radius + 1,
        center - crop_radius : center + crop_radius + 1,
    ]
    cropped = axes[1].imshow(center_crop, cmap="magma")
    axes[1].set_title("Center 201 × 201 crop")
    axes[1].axis("off")
    figure.colorbar(cropped, ax=axes[1], fraction=0.046)

    figure.tight_layout()
    figure.savefig(
        RESULTS_DIR / f"kernel_epoch_{epoch:03d}.png",
        dpi=180,
    )
    plt.close(figure)


def save_prediction_plot(batch: dict, epoch: int) -> None:
    sharp = batch["sharp"].squeeze().numpy()
    blurred = batch["blurred"].squeeze().numpy()
    prediction = batch["prediction"].squeeze().numpy()
    residual = np.abs(prediction - blurred)

    figure, axes = plt.subplots(1, 4, figsize=(24, 6))

    panels = [
        (sharp, "Sharp input, PSF-shifted", "gray"),
        (blurred, "Real blurred target, PSF-shifted", "gray"),
        (prediction, "Forward-model prediction", "gray"),
        (residual, "Absolute residual", "magma"),
    ]

    for axis, (image, title, cmap) in zip(axes, panels):
        if title == "Absolute residual":
            vmax = float(np.percentile(image, 99.5))
            shown = axis.imshow(
                image,
                cmap=cmap,
                vmin=0,
                vmax=max(vmax, 1e-8),
                aspect="auto",
            )
        else:
            shown = axis.imshow(
                image,
                cmap=cmap,
                aspect="auto",
            )

        axis.set_title(title)
        axis.axis("off")
        figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)

    figure.suptitle(
        f"Level 5 forward validation — epoch {epoch} — "
        f"{batch['id']}",
        fontsize=15,
    )
    figure.tight_layout()

    figure.savefig(
        RESULTS_DIR / f"validation_epoch_{epoch:03d}.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def save_checkpoint(
    model: BlurOp,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: list[dict],
) -> None:
    checkpoint = {
        "level": 5,
        "epoch": epoch,
        "kernel_size": KERNEL_SIZE,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "config": {
            "epochs": FORWARD_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "adam_eps": ADAM_EPS,
            "loss": "1e-4 * sum((prediction-target)^2) / batch",
            "padding_mode": "reflect",
            "kernel_constraint": "clamp_min(0.0) after optimizer.step",
            "background_shift": "Times PSF calibration",
        },
    }

    epoch_path = CHECKPOINT_DIR / f"epoch_{epoch:03d}.pt"
    final_path = CHECKPOINT_DIR / "forward_model_level05.pt"

    torch.save(checkpoint, epoch_path)
    torch.save(checkpoint, final_path)

    np.save(
        CHECKPOINT_DIR / "kernel_level05.npy",
        model.conv2d.weight.detach().cpu().numpy(),
    )

    radial_data = {
        "epoch": epoch,
        "rd_fac": float(model.rd_fac.detach().cpu()),
        "rd_params_internal": [
            float(value)
            for value in model.rd_params.detach().cpu()
        ],
        "rd_params_effective": [
            float(value / model.rd_fac.detach().cpu())
            for value in model.rd_params.detach().cpu()
        ],
    }

    with (CHECKPOINT_DIR / "radial_params_level05.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(radial_data, file, indent=2)

    with (RESULTS_DIR / "loss_history.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(history, file, indent=2)


# ============================================================
# TRAINING
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--epochs",
        type=int,
        default=FORWARD_EPOCHS,
        help="Use --epochs 1 for the first real-data validation run.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This full-resolution model must use GPU."
        )

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            "split.json is missing. Run 02_make_level5_split.py first."
        )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split = json.load(file)

    train_dataset = ShiftedHDCDataset(split["train"])
    validation_dataset = ShiftedHDCDataset(split["validation"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = BlurOp(
        inp_size=2360,
        kernel_size=KERNEL_SIZE,
        rd_params=(0.2, 0.2),
        rd_fac=1e-3,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        eps=ADAM_EPS,
    )

    history = []

    print("==============================================")
    print("LEVEL 5 FORWARD-MODEL TRAINING")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))
    print("Kernel size:", KERNEL_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", args.epochs)
    print("==============================================")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()

        train_losses = []

        for batch in train_loader:
            sharp = batch["sharp"].to(device, non_blocking=True)
            blurred = batch["blurred"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(sharp)
            loss = forward_loss(prediction, blurred)

            loss.backward()
            optimizer.step()

            # Exact released implementation constraint.
            model.enforce_nonnegative_kernel()

            train_losses.append(float(loss.detach().cpu()))

        validation_loss, validation_batch = validate(
            model,
            validation_loader,
            device,
        )

        kernel = model.conv2d.weight.detach()
        center = KERNEL_SIZE // 2

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": validation_loss,
            "kernel_min": float(kernel.min().cpu()),
            "kernel_max": float(kernel.max().cpu()),
            "kernel_sum": float(kernel.sum().cpu()),
            "kernel_center": float(
                kernel[0, 0, center, center].cpu()
            ),
            "rd_params_internal": [
                float(value)
                for value in model.rd_params.detach().cpu()
            ],
            "rd_params_effective": [
                float(value / model.rd_fac.detach().cpu())
                for value in model.rd_params.detach().cpu()
            ],
            "epoch_seconds": round(
                time.perf_counter() - epoch_start,
                2,
            ),
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train={row['train_loss']:.6f} | "
            f"val={row['validation_loss']:.6f} | "
            f"kernel sum={row['kernel_sum']:.6f} | "
            f"center={row['kernel_center']:.6f} | "
            f"rd={row['rd_params_effective']} | "
            f"time={row['epoch_seconds']:.1f}s"
        )

        save_loss_plot(history)

        if epoch % PLOT_EVERY_EPOCHS == 0 or epoch == 1:
            save_kernel_plot(model, epoch)
            save_prediction_plot(validation_batch, epoch)

        if epoch % SAVE_EVERY_EPOCHS == 0 or epoch == args.epochs:
            save_checkpoint(model, optimizer, epoch, history)

    print("\nTRAINING COMPLETE")
    print(
        "Final checkpoint:",
        CHECKPOINT_DIR / "forward_model_level05.pt",
    )


if __name__ == "__main__":
    main()