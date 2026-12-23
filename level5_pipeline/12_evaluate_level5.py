from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
LEVEL_DIR = BASE_DIR / "raw_data" / "step5"
SPLIT_PATH = BASE_DIR / "results" / "level_05" / "split.json"

FORWARD_CHECKPOINT = (
    BASE_DIR
    / "checkpoints"
    / "level_05"
    / "forward"
    / "epoch_005.pt"
)

DEBLUR_CHECKPOINT = (
    BASE_DIR
    / "checkpoints"
    / "level_05"
    / "finetune"
    / "finetune_best.pt"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "level_05"
    / "final_test"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_module(filename: str, module_name: str):
    path = BASE_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tiff(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image_8bit = image.point(
            lambda value: value / 256.0
        ).convert("L")
        array = np.asarray(image_8bit, dtype=np.float32) / 255.0

    return torch.from_numpy(array).unsqueeze(0)


def metrics(prediction, target):
    error = prediction - target
    mse = error.square().mean().item()
    rmse = np.sqrt(mse)
    relative_l2 = (
        torch.linalg.vector_norm(error)
        / torch.linalg.vector_norm(target).clamp_min(1e-12)
    ).item()
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))

    return {
        "mse": mse,
        "rmse": float(rmse),
        "relative_l2": relative_l2,
        "psnr_db": float(psnr),
    }


def save_result(
    sample_id,
    blurred_display,
    sharp_display,
    prediction_display,
    text,
):
    blurred = blurred_display.squeeze().cpu().numpy()
    sharp = sharp_display.squeeze().cpu().numpy()
    prediction = prediction_display.squeeze().cpu().numpy()
    residual = np.abs(prediction - sharp)

    figure, axes = plt.subplots(1, 4, figsize=(24, 6))

    panels = [
        (blurred, "Blurred CAM02 input", "gray"),
        (prediction, "Deblurred prediction", "gray"),
        (sharp, "Sharp CAM01 target", "gray"),
        (residual, "Absolute residual", "magma"),
    ]

    for axis, (image, title, cmap) in zip(axes, panels):
        if cmap == "magma":
            vmax = max(float(np.percentile(image, 99.5)), 1e-8)
            shown = axis.imshow(
                image,
                cmap=cmap,
                vmin=0.0,
                vmax=vmax,
                aspect="auto",
            )
        else:
            shown = axis.imshow(
                image,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                aspect="auto",
            )

        axis.set_title(title)
        axis.axis("off")
        figure.colorbar(shown, ax=axis, fraction=0.046)

    figure.suptitle(
        f"{sample_id}\nTarget text: {' | '.join(text)}",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / f"{sample_id}_result.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")

    unet_module = load_module(
        "09_unet_level5.py",
        "unet_level5",
    )

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split = json.load(file)

    pipeline = unet_module.Level5DeblurPipeline(
        base_features=8,
    ).to(device)

    pipeline.load_forward_checkpoint(
        FORWARD_CHECKPOINT,
        device,
    )

    checkpoint = torch.load(
        DEBLUR_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    pipeline.deblurrer.load_state_dict(
        checkpoint["model_state_dict"]
    )
    pipeline.eval()

    sharp_psf = load_tiff(
        LEVEL_DIR
        / "Times"
        / "CAM01"
        / "focusStep_5_PSF.tif"
    ).to(device)

    blurred_psf = load_tiff(
        LEVEL_DIR
        / "Times"
        / "CAM02"
        / "focusStep_5_PSF.tif"
    ).to(device)

    results = []

    print("FINAL LEVEL-5 TEST")
    print("Samples evaluated:", len(split["test"]))
    print("Test IDs:", [item["id"] for item in split["test"]])

    with torch.no_grad():
        for sample in split["test"]:
            sharp_original = load_tiff(
                LEVEL_DIR / sample["sharp"]
            ).to(device)

            blurred_original = load_tiff(
                LEVEL_DIR / sample["blurred"]
            ).to(device)

            sharp_shifted = sharp_original - sharp_psf
            blurred_shifted = blurred_original - blurred_psf

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                prediction_shifted = pipeline(
                    blurred_shifted.unsqueeze(0)
                ).squeeze(0).float()

            result_metrics = metrics(
                prediction_shifted,
                sharp_shifted,
            )
            result_metrics["id"] = sample["id"]
            result_metrics["font"] = sample["font"]

            text_path = LEVEL_DIR / sample["text"]
            text = [
                line.rstrip()
                for line in text_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

            # Add camera backgrounds back for visual comparison.
            blurred_display = (
                blurred_shifted + blurred_psf
            ).clamp(0.0, 1.0)

            sharp_display = (
                sharp_shifted + sharp_psf
            ).clamp(0.0, 1.0)

            prediction_display = (
                prediction_shifted + sharp_psf
            ).clamp(0.0, 1.0)

            save_result(
                sample_id=sample["id"],
                blurred_display=blurred_display,
                sharp_display=sharp_display,
                prediction_display=prediction_display,
                text=text,
            )

            results.append(result_metrics)

            print(
                f"{sample['id']} | "
                f"MSE={result_metrics['mse']:.6f} | "
                f"PSNR={result_metrics['psnr_db']:.2f} dB | "
                f"relative L2={result_metrics['relative_l2']:.4f}"
            )

    summary = {
        "checkpoint": str(DEBLUR_CHECKPOINT),
        "test_ids": [item["id"] for item in split["test"]],
        "metrics": results,
        "mean": {
            "mse": float(np.mean([x["mse"] for x in results])),
            "psnr_db": float(
                np.mean([x["psnr_db"] for x in results])
            ),
            "relative_l2": float(
                np.mean([x["relative_l2"] for x in results])
            ),
        },
    }

    with (OUTPUT_DIR / "metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nFINAL TEST COMPLETE")
    print("Mean metrics:", summary["mean"])
    print("Images saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()