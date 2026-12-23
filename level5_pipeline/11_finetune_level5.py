from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


BASE_DIR = Path(__file__).resolve().parent

FORWARD_CHECKPOINT = (
    BASE_DIR
    / "checkpoints"
    / "level_05"
    / "forward"
    / "epoch_005.pt"
)

PRETRAIN_CHECKPOINT = (
    BASE_DIR
    / "checkpoints"
    / "level_05"
    / "pretrain_text_only"
    / "pretrain_latest.pt"
)

SPLIT_PATH = (
    BASE_DIR
    / "results"
    / "level_05"
    / "split.json"
)

OUTPUT_DIR = (
    BASE_DIR
    / "checkpoints"
    / "level_05"
    / "finetune"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 10
LEARNING_RATE = 1e-5
BATCH_SIZE = 1


def load_module(filename: str, module_name: str):
    path = BASE_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")

    unet_module = load_module(
        "09_unet_level5.py",
        "unet_level5",
    )
    forward_module = load_module(
        "05_train_forward_model.py",
        "forward_training",
    )

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split = json.load(file)

    train_dataset = forward_module.ShiftedHDCDataset(
        split["train"]
    )
    validation_dataset = forward_module.ShiftedHDCDataset(
        split["validation"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    pipeline = unet_module.Level5DeblurPipeline(
        base_features=8,
    ).to(device)

    pipeline.load_forward_checkpoint(
        FORWARD_CHECKPOINT,
        device,
    )

    pretrained = torch.load(
        PRETRAIN_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    pipeline.deblurrer.load_state_dict(
        pretrained["model_state_dict"]
    )

    for parameter in pipeline.forward_model.parameters():
        parameter.requires_grad_(False)

    pipeline.forward_model.eval()

    optimizer = torch.optim.AdamW(
        pipeline.deblurrer.parameters(),
        lr=LEARNING_RATE,
    )

    scaler = torch.amp.GradScaler("cuda")
    best_validation_loss = float("inf")
    history = []

    print("==============================================")
    print("LEVEL-5 REAL-DATA FINE-TUNING")
    print("Synthetic sanity dataset: NOT AVAILABLE")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))
    print("Epochs:", args.epochs)
    print("==============================================")

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        pipeline.deblurrer.train()
        train_losses = []

        for batch in train_loader:
            blurred = batch["blurred"].to(
                device,
                non_blocking=True,
            )
            sharp = batch["sharp"].to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                prediction = pipeline(blurred)
                loss = (
                    (prediction - sharp).abs().mean()
                    + 0.1 * (prediction - sharp).square().mean()
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(float(loss.detach().cpu()))

        pipeline.deblurrer.eval()
        validation_losses = []

        with torch.no_grad():
            for batch in validation_loader:
                blurred = batch["blurred"].to(
                    device,
                    non_blocking=True,
                )
                sharp = batch["sharp"].to(
                    device,
                    non_blocking=True,
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    prediction = pipeline(blurred)
                    validation_loss = (
                        (prediction - sharp).abs().mean()
                        + 0.1
                        * (prediction - sharp).square().mean()
                    )

                validation_losses.append(
                    float(validation_loss.detach().cpu())
                )

        train_loss = float(np.mean(train_losses))
        validation_loss = float(np.mean(validation_losses))
        elapsed = time.perf_counter() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "seconds": elapsed,
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train={train_loss:.6f} | "
            f"val={validation_loss:.6f} | "
            f"time={elapsed:.1f}s"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": pipeline.deblurrer.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "config": {
                "level": 5,
                "mode": "text_only",
                "sanity_dataset": "unavailable",
                "base_features": 8,
                "learning_rate": LEARNING_RATE,
                "train_samples": 178,
                "validation_samples": 20,
                "forward_checkpoint": str(FORWARD_CHECKPOINT),
                "pretrain_checkpoint": str(PRETRAIN_CHECKPOINT),
            },
        }

        torch.save(
            checkpoint,
            OUTPUT_DIR / "finetune_latest.pt",
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                checkpoint,
                OUTPUT_DIR / "finetune_best.pt",
            )
            print("  Saved new best checkpoint.")

        with (OUTPUT_DIR / "history.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=2)

    print("\nFINE-TUNING COMPLETE")
    print("Best checkpoint:", OUTPUT_DIR / "finetune_best.pt")


if __name__ == "__main__":
    main()