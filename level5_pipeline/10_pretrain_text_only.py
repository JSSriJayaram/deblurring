from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints" / "level_05" / "pretrain_text_only"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

FORWARD_CHECKPOINT = (
    BASE_DIR
    / "checkpoints"
    / "level_05"
    / "forward"
    / "epoch_005.pt"
)

SEED = 1234
DEFAULT_SAMPLES = 1_000
DEFAULT_EPOCHS = 1
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
NOISE_VARIANCE = 0.001


def load_module(filename: str, module_name: str):
    path = BASE_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help="Synthetic samples per epoch.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda")

    unet_module = load_module(
        "09_unet_level5.py",
        "unet_level5",
    )
    synthetic_module = load_module(
        "07_synthetic_text_dataset.py",
        "synthetic_text_dataset",
    )

    pipeline = unet_module.Level5DeblurPipeline(
        base_features=8,
    ).to(device)

    pipeline.load_forward_checkpoint(
        FORWARD_CHECKPOINT,
        device,
    )

    pipeline.forward_model.eval()

    for parameter in pipeline.forward_model.parameters():
        parameter.requires_grad_(False)

    dataset = synthetic_module.SyntheticHDCDataset(
        forward_model=pipeline.forward_model,
        length=args.samples,
        noise_variance=NOISE_VARIANCE,
        seed=SEED,
        device=device,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        pipeline.deblurrer.parameters(),
        lr=LEARNING_RATE,
    )

    scaler = torch.amp.GradScaler("cuda")

    history = []

    print("==============================================")
    print("LEVEL-5 TEXT-ONLY SYNTHETIC PRETRAINING")
    print("Natural-image sanity dataset: NOT AVAILABLE")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Samples per epoch:", args.samples)
    print("Epochs:", args.epochs)
    print("Batch size:", BATCH_SIZE)
    print("==============================================")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        pipeline.deblurrer.train()

        losses = []

        for batch_index, batch in enumerate(loader, start=1):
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

                # L1 + a small MSE term gives stable text reconstruction.
                l1_loss = (prediction - sharp).abs().mean()
                mse_loss = (prediction - sharp).square().mean()
                loss = l1_loss + 0.1 * mse_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            losses.append(float(loss.detach().cpu()))

            if batch_index % 50 == 0 or batch_index == 1:
                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"sample {batch_index}/{args.samples} | "
                    f"loss={losses[-1]:.6f}"
                )

        average_loss = float(np.mean(losses))
        elapsed = time.perf_counter() - epoch_start

        row = {
            "epoch": epoch,
            "samples": args.samples,
            "loss": average_loss,
            "seconds": elapsed,
        }
        history.append(row)

        print(
            f"Epoch {epoch} complete | "
            f"mean loss={average_loss:.6f} | "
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
                "samples_per_epoch": args.samples,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "noise_variance": NOISE_VARIANCE,
                "forward_checkpoint": str(FORWARD_CHECKPOINT),
            },
        }

        torch.save(
            checkpoint,
            CHECKPOINT_DIR / "pretrain_latest.pt",
        )

        with (CHECKPOINT_DIR / "history.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=2)

    print("\nTEXT-ONLY PRETRAINING COMPLETE")
    print(
        "Checkpoint:",
        CHECKPOINT_DIR / "pretrain_latest.pt",
    )


if __name__ == "__main__":
    main()