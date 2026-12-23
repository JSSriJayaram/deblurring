
from __future__ import annotations

import importlib.util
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
LEVEL_DIR = BASE_DIR / "raw_data" / "step5"
SPLIT_PATH = BASE_DIR / "results" / "level_05" / "split.json"
HISTORY_PATH = (
    BASE_DIR / "results" / "level_05" / "forward_model"
    / "loss_history.json"
)
CHECKPOINT_DIR = BASE_DIR / "checkpoints" / "level_05" / "forward"
OUTPUT_DIR = (
    BASE_DIR / "results" / "level_05"
    / "forward_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD FORWARD OPERATOR
# ============================================================

def load_blur_op_class():
    path = BASE_DIR / "04_forward_operator.py"

    spec = importlib.util.spec_from_file_location(
        "forward_operator",
        path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.BlurOp


BlurOp = load_blur_op_class()


# ============================================================
# TIFF LOADING — SAME AS TRAINING
# ============================================================

def load_hdc_tiff(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image_8bit = image.point(
            lambda value: value * (1.0 / 256.0)
        ).convert("L")

        array = np.asarray(image_8bit, dtype=np.float32) / 255.0

    return torch.from_numpy(array).unsqueeze(0)


def load_psf_backgrounds() -> tuple[torch.Tensor, torch.Tensor]:
    sharp_psf = load_hdc_tiff(
        LEVEL_DIR / "Times" / "CAM01" / "focusStep_5_PSF.tif"
    )
    blurred_psf = load_hdc_tiff(
        LEVEL_DIR / "Times" / "CAM02" / "focusStep_5_PSF.tif"
    )

    return sharp_psf, blurred_psf


# ============================================================
# METRICS
# ============================================================

def metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict:
    error = prediction - target

    mse = error.square().mean().item()
    l2 = torch.linalg.vector_norm(error).item()
    target_l2 = torch.linalg.vector_norm(target).item()
    relative_l2 = l2 / max(target_l2, 1e-12)

    # Data range is 1.0 because repository-normalized images are [0, 1].
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))

    return {
        "mse": mse,
        "relative_l2": relative_l2,
        "psnr_db": psnr,
    }


# ============================================================
# VISUALIZATION
# ============================================================

def save_validation_figure(
    sample_id: str,
    sharp_original: torch.Tensor,
    blurred_original: torch.Tensor,
    predicted_original: torch.Tensor,
    epoch: int,
) -> None:
    sharp = sharp_original.squeeze().numpy()
    blurred = blurred_original.squeeze().numpy()
    predicted = predicted_original.squeeze().numpy()
    residual = np.abs(predicted - blurred)

    figure, axes = plt.subplots(1, 4, figsize=(24, 6))

    panels = [
        (sharp, "Sharp CAM01", "gray", 0.0, 1.0),
        (blurred, "Real blurred CAM02", "gray", 0.0, 1.0),
        (predicted, "Predicted blur", "gray", 0.0, 1.0),
        (
            residual,
            "|Predicted − real|",
            "magma",
            0.0,
            max(float(np.percentile(residual, 99.5)), 1e-8),
        ),
    ]

    for axis, (image, title, cmap, vmin, vmax) in zip(axes, panels):
        shown = axis.imshow(
            image,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )
        axis.set_title(title)
        axis.axis("off")
        figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)

    figure.suptitle(
        f"Forward-model validation — {sample_id} — epoch {epoch}",
        fontsize=15,
    )
    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / f"{sample_id}_epoch_{epoch:03d}.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def save_kernel_analysis(model: BlurOp, epoch: int) -> None:
    kernel = model.conv2d.weight.detach().cpu().squeeze().numpy()
    size = kernel.shape[0]
    center = size // 2

    y, x = np.indices(kernel.shape)
    radius = np.sqrt((x - center) ** 2 + (y - center) ** 2)
    radius_int = radius.astype(np.int32)

    radial_sum = np.bincount(
        radius_int.ravel(),
        weights=kernel.ravel(),
    )
    radial_count = np.bincount(radius_int.ravel())
    radial_profile = radial_sum / np.maximum(radial_count, 1)

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))

    shown = axes[0].imshow(kernel, cmap="magma")
    axes[0].set_title("Full 701 × 701 kernel")
    axes[0].axis("off")
    figure.colorbar(shown, ax=axes[0], fraction=0.046)

    crop_radius = 100
    crop = kernel[
        center - crop_radius : center + crop_radius + 1,
        center - crop_radius : center + crop_radius + 1,
    ]
    shown = axes[1].imshow(crop, cmap="magma")
    axes[1].set_title("Center 201 × 201 crop")
    axes[1].axis("off")
    figure.colorbar(shown, ax=axes[1], fraction=0.046)

    axes[2].plot(radial_profile)
    axes[2].set_title("Kernel radial profile")
    axes[2].set_xlabel("Radius, pixels")
    axes[2].set_ylabel("Mean kernel value")
    axes[2].grid(alpha=0.3)

    figure.suptitle(
        f"Selected Level-5 forward model — epoch {epoch}",
        fontsize=15,
    )
    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / "selected_kernel_analysis.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


# ============================================================
# MAIN
# ============================================================

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    with HISTORY_PATH.open("r", encoding="utf-8") as file:
        history = json.load(file)

    # Select the epoch using only validation loss.
    best = min(history, key=lambda row: row["validation_loss"])
    best_epoch = best["epoch"]

    checkpoint_path = CHECKPOINT_DIR / f"epoch_{best_epoch:03d}.pt"

    print("Selected checkpoint by lowest validation loss")
    print(f"Epoch: {best_epoch}")
    print(f"Validation loss: {best['validation_loss']:.6f}")
    print(f"Checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cuda",
        weights_only=False,
    )

    model = BlurOp(
        inp_size=2360,
        kernel_size=701,
        rd_params=(0.2, 0.2),
        rd_fac=1e-3,
    ).cuda()

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split = json.load(file)

    sharp_background, blurred_background = load_psf_backgrounds()
    sharp_background = sharp_background.cuda()
    blurred_background = blurred_background.cuda()

    all_metrics = []
    visualized_fonts = set()

    with torch.no_grad():
        for sample in split["validation"]:
            sharp_original = load_hdc_tiff(
                LEVEL_DIR / sample["sharp"]
            ).unsqueeze(0).cuda()

            blurred_original = load_hdc_tiff(
                LEVEL_DIR / sample["blurred"]
            ).unsqueeze(0).cuda()

            # Same shifted domain used while fitting the forward model.
            sharp_shifted = sharp_original - sharp_background
            blurred_shifted = blurred_original - blurred_background

            predicted_shifted = model(sharp_shifted)

            # Add the calibration background back for physical visual plots.
            predicted_original = (
                predicted_shifted + blurred_background
            ).clamp(0.0, 1.0)

            sample_metrics = metrics(
                predicted_shifted,
                blurred_shifted,
            )
            sample_metrics["id"] = sample["id"]
            sample_metrics["font"] = sample["font"]
            all_metrics.append(sample_metrics)

            # Save one validation plot per font.
            if sample["font"] not in visualized_fonts:
                save_validation_figure(
                    sample_id=sample["id"],
                    sharp_original=sharp_original.cpu(),
                    blurred_original=blurred_original.cpu(),
                    predicted_original=predicted_original.cpu(),
                    epoch=best_epoch,
                )
                visualized_fonts.add(sample["font"])

    summary = {
        "selected_epoch": best_epoch,
        "selected_validation_loss": best["validation_loss"],
        "checkpoint": str(checkpoint_path),
        "kernel": {
            "minimum": float(
                model.conv2d.weight.min().detach().cpu()
            ),
            "maximum": float(
                model.conv2d.weight.max().detach().cpu()
            ),
            "sum": float(
                model.conv2d.weight.sum().detach().cpu()
            ),
        },
        "radial_parameters_effective": [
            float(value / model.rd_fac.detach().cpu())
            for value in model.rd_params.detach().cpu()
        ],
        "validation_average": {
            "mse": float(
                np.mean([item["mse"] for item in all_metrics])
            ),
            "relative_l2": float(
                np.mean(
                    [item["relative_l2"] for item in all_metrics]
                )
            ),
            "psnr_db": float(
                np.mean([item["psnr_db"] for item in all_metrics])
            ),
        },
        "per_sample": all_metrics,
    }

    save_kernel_analysis(model, best_epoch)

    with (OUTPUT_DIR / "validation_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nVALIDATION COMPLETE")
    print(
        "Mean MSE:",
        f"{summary['validation_average']['mse']:.8f}",
    )
    print(
        "Mean relative L2:",
        f"{summary['validation_average']['relative_l2']:.6f}",
    )
    print(
        "Mean PSNR:",
        f"{summary['validation_average']['psnr_db']:.2f} dB",
    )
    print(
        "Effective radial parameters:",
        summary["radial_parameters_effective"],
    )
    print(f"\nResults: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()