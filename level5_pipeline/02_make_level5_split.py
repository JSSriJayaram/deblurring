from __future__ import annotations

import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 1234
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "raw_data"
LEVEL_DIR = DATA_ROOT / "step5"
RESULTS_DIR = BASE_DIR / "results" / "level_05"
SPLIT_PATH = RESULTS_DIR / "split.json"

FONTS = ("Times", "Verdana")

# Total: 178 train + 20 validation + 2 final test = 200.
# This is stratified: each font contributes 89 / 10 / 1.
PER_FONT_COUNTS = {
    "train": 89,
    "validation": 10,
    "test": 1,
}


# ============================================================
# HELPERS
# ============================================================

def sample_number(filename: str) -> int:
    match = re.search(r"sample_(\d+)\.tif$", filename, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Cannot read sample number from: {filename}")
    return int(match.group(1))


def is_text_sample(path: Path) -> bool:
    return (
        path.suffix.lower() == ".tif"
        and "sample_" in path.name.lower()
        and not path.name.startswith("._")
    )


def collect_font_pairs(font: str) -> list[dict]:
    cam01_dir = LEVEL_DIR / font / "CAM01"
    cam02_dir = LEVEL_DIR / font / "CAM02"

    if not cam01_dir.exists() or not cam02_dir.exists():
        raise FileNotFoundError(
            f"Missing required folders for {font}:\n"
            f"  {cam01_dir}\n"
            f"  {cam02_dir}"
        )

    sharp_files = {
        path.name: path
        for path in cam01_dir.glob("*.tif")
        if is_text_sample(path)
    }
    blurred_files = {
        path.name: path
        for path in cam02_dir.glob("*.tif")
        if is_text_sample(path)
    }

    missing_in_cam02 = sorted(set(sharp_files) - set(blurred_files))
    missing_in_cam01 = sorted(set(blurred_files) - set(sharp_files))

    if missing_in_cam02 or missing_in_cam01:
        raise RuntimeError(
            f"{font} has unmatched TIFF files.\n"
            f"Missing in CAM02: {missing_in_cam02}\n"
            f"Missing in CAM01: {missing_in_cam01}"
        )

    pairs = []

    for filename in sorted(sharp_files, key=sample_number):
        sharp_path = sharp_files[filename]
        blurred_path = blurred_files[filename]
        text_path = sharp_path.with_suffix(".txt")

        if not text_path.exists():
            raise FileNotFoundError(
                f"Missing text target for {font}: {text_path}"
            )

        pairs.append(
            {
                "id": f"{font.lower()}_{sample_number(filename):04d}",
                "font": font,
                "sample_number": sample_number(filename),
                "sharp": str(sharp_path.relative_to(LEVEL_DIR)),
                "blurred": str(blurred_path.relative_to(LEVEL_DIR)),
                "text": str(text_path.relative_to(LEVEL_DIR)),
            }
        )

    if len(pairs) != 100:
        raise RuntimeError(
            f"Expected 100 text pairs for {font}, found {len(pairs)}."
        )

    return pairs


def main():
    if not LEVEL_DIR.exists():
        raise FileNotFoundError(
            f"Level-5 data folder not found: {LEVEL_DIR}\n"
            "Run 01_prepare_and_check_level5.py first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Never overwrite an existing split accidentally.
    if SPLIT_PATH.exists():
        raise FileExistsError(
            f"{SPLIT_PATH} already exists.\n"
            "This protects experiment reproducibility. Delete it manually "
            "only if you intentionally want a brand-new split."
        )

    split = {
        "level": 5,
        "seed": SEED,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(LEVEL_DIR),
        "protocol": {
            "train": 178,
            "validation": 20,
            "test": 2,
            "note": (
                "Stratified by font: 89 train, 10 validation, and "
                "1 held-out final-test sample from each font."
            ),
        },
        "train": [],
        "validation": [],
        "test": [],
    }

    for font_index, font in enumerate(FONTS):
        pairs = collect_font_pairs(font)

        # Separate reproducible shuffle for each font.
        font_rng = random.Random(SEED + font_index)
        font_rng.shuffle(pairs)

        train_end = PER_FONT_COUNTS["train"]
        validation_end = train_end + PER_FONT_COUNTS["validation"]

        split["train"].extend(pairs[:train_end])
        split["validation"].extend(
            pairs[train_end:validation_end]
        )
        split["test"].extend(
            pairs[validation_end:]
        )

    # Shuffle only ordering within a split; membership remains fixed.
    for offset, split_name in enumerate(
        ("train", "validation", "test")
    ):
        random.Random(SEED + 100 + offset).shuffle(
            split[split_name]
        )

    expected = {"train": 178, "validation": 20, "test": 2}
    actual = {
        name: len(split[name])
        for name in expected
    }

    if actual != expected:
        raise RuntimeError(
            f"Incorrect split sizes. Expected {expected}, got {actual}."
        )

    all_ids = [
        sample["id"]
        for name in ("train", "validation", "test")
        for sample in split[name]
    ]

    if len(all_ids) != 200 or len(set(all_ids)) != 200:
        raise RuntimeError(
            "Split integrity failure: samples are missing or duplicated."
        )

    with SPLIT_PATH.open("w", encoding="utf-8") as file:
        json.dump(split, file, indent=2)

    print("SPLIT CREATED SUCCESSFULLY")
    print(f"Train:      {len(split['train'])}")
    print(f"Validation: {len(split['validation'])}")
    print(f"Final test: {len(split['test'])}")
    print()

    for split_name in ("train", "validation", "test"):
        by_font = {}
        for sample in split[split_name]:
            by_font[sample["font"]] = (
                by_font.get(sample["font"], 0) + 1
            )
        print(f"{split_name}: {by_font}")

    print(f"\nSaved immutable split: {SPLIT_PATH}")
    print("\nFinal test IDs — do not use these during training:")
    for sample in split["test"]:
        print(f"  {sample['id']}")


if __name__ == "__main__":
    main()