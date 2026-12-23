from __future__ import annotations

import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ZIP_PATH = BASE_DIR / "HDC2021_step5.zip"
DATA_ROOT = BASE_DIR / "raw_data"
EXPECTED_LEVEL_DIR = "step5"
RESULTS_DIR = BASE_DIR / "results" / "level_05"

TEXT_FONTS = ("Times", "Verdana")
CALIBRATION_NAMES = {"LSF_X", "LSF_Y", "PSF"}


# ============================================================
# HELPERS
# ============================================================

def is_macos_metadata(path: Path) -> bool:
    return path.name.startswith("._") or "__MACOSX" in path.parts


def sample_key(path: Path) -> str:
    """
    Converts file names into a camera-independent matching key.

    Example:
    focusStep_5_timesR_size_30_sample_0001.tif
    blurStep_5_timesR_size_30_sample_0001.tif
    -> step_5_timesr_size_30_sample_0001
    """
    name = path.stem.lower()
    name = name.replace("focusstep_", "step_")
    name = name.replace("blurstep_", "step_")
    return name


def calibration_name(path: Path) -> str | None:
    upper = path.stem.upper()
    for name in CALIBRATION_NAMES:
        if upper.endswith(name):
            return name
    return None


def inspect_tiff(path: Path) -> dict:
    try:
        with Image.open(path) as image:
            image.load()
            array = np.asarray(image)

            return {
                "path": str(path),
                "size_wh": list(image.size),
                "mode": image.mode,
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "min": float(array.min()),
                "max": float(array.max()),
                "corrupt": False,
            }
    except (UnidentifiedImageError, OSError, ValueError) as error:
        return {
            "path": str(path),
            "corrupt": True,
            "error": str(error),
        }


# ============================================================
# EXTRACT ZIP ONCE
# ============================================================

def extract_if_needed() -> Path:
    level_dir = DATA_ROOT / EXPECTED_LEVEL_DIR

    if level_dir.exists():
        print(f"Using already extracted dataset: {level_dir}")
        return level_dir

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset ZIP was not found:\n  {ZIP_PATH}\n"
            "Put HDC2021_step5.zip beside this script."
        )

    print(f"Extracting {ZIP_PATH.name} to {DATA_ROOT} ...")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(DATA_ROOT)

    if not level_dir.exists():
        candidates = [
            path for path in DATA_ROOT.rglob(EXPECTED_LEVEL_DIR)
            if path.is_dir()
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                "Extraction completed, but exactly one step5 folder "
                f"was not found. Candidates: {candidates}"
            )
        level_dir = candidates[0]

    print(f"Extraction complete: {level_dir}")
    return level_dir


# ============================================================
# DATASET VALIDATION
# ============================================================

def collect_files(level_dir: Path):
    records = defaultdict(lambda: {"CAM01": [], "CAM02": []})

    for font in TEXT_FONTS:
        font_dir = level_dir / font

        if not font_dir.exists():
            raise RuntimeError(
                f"Required font folder is missing: {font_dir}"
            )

        for camera in ("CAM01", "CAM02"):
            camera_dir = font_dir / camera

            if not camera_dir.exists():
                raise RuntimeError(
                    f"Required camera folder is missing: {camera_dir}"
                )

            files = sorted(
                path for path in camera_dir.glob("*.tif")
                if not is_macos_metadata(path)
            )
            records[font][camera] = files

    return records


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    level_dir = extract_if_needed()
    records = collect_files(level_dir)

    report = {
        "dataset_root": str(level_dir),
        "fonts": {},
        "all_checks_passed": False,
    }

    all_errors = []

    print("\n================ DATASET REPORT ================\n")
    print(f"Level folder: {level_dir}\n")

    for font in TEXT_FONTS:
        cam01 = records[font]["CAM01"]
        cam02 = records[font]["CAM02"]

        cam01_text = [
            path for path in cam01
            if calibration_name(path) is None
        ]
        cam02_text = [
            path for path in cam02
            if calibration_name(path) is None
        ]

        cam01_calibration = {
            calibration_name(path): path
            for path in cam01
            if calibration_name(path) is not None
        }
        cam02_calibration = {
            calibration_name(path): path
            for path in cam02
            if calibration_name(path) is not None
        }

        cam01_keys = {sample_key(path): path for path in cam01_text}
        cam02_keys = {sample_key(path): path for path in cam02_text}

        missing_blurred = sorted(set(cam01_keys) - set(cam02_keys))
        missing_sharp = sorted(set(cam02_keys) - set(cam01_keys))
        matched_keys = sorted(set(cam01_keys) & set(cam02_keys))

        missing_text_files = []
        for key in matched_keys:
            sharp_tif = cam01_keys[key]
            text_path = sharp_tif.with_suffix(".txt")
            if not text_path.exists():
                missing_text_files.append(str(text_path))

        representative = (
            [cam01_text[0], cam02_text[0]]
            + list(cam01_calibration.values())
            + list(cam02_calibration.values())
        )
        representative_info = [
            inspect_tiff(path) for path in representative
        ]
        corrupted = [
            item for item in representative_info
            if item["corrupt"]
        ]

        print(f"{font}")
        print(f"  CAM01 TIFF files: {len(cam01)}")
        print(f"  CAM02 TIFF files: {len(cam02)}")
        print(f"  matched normal text pairs: {len(matched_keys)}")
        print(f"  missing blurred counterparts: {len(missing_blurred)}")
        print(f"  missing sharp counterparts: {len(missing_sharp)}")
        print(f"  missing text targets: {len(missing_text_files)}")
        print(
            "  CAM01 calibration: "
            f"{sorted(cam01_calibration.keys())}"
        )
        print(
            "  CAM02 calibration: "
            f"{sorted(cam02_calibration.keys())}"
        )

        for item in representative_info:
            if not item["corrupt"]:
                print(
                    f"  TIFF: {Path(item['path']).name} | "
                    f"size={item['size_wh']} | mode={item['mode']} | "
                    f"dtype={item['dtype']} | range="
                    f"[{item['min']:.1f}, {item['max']:.1f}]"
                )

        font_errors = []

        if len(matched_keys) != 100:
            font_errors.append(
                f"Expected 100 matched text pairs, got {len(matched_keys)}."
            )
        if missing_blurred:
            font_errors.append("Some CAM01 images lack CAM02 partners.")
        if missing_sharp:
            font_errors.append("Some CAM02 images lack CAM01 partners.")
        if corrupted:
            font_errors.append("At least one representative TIFF is corrupt.")

        report["fonts"][font] = {
            "cam01_tiff_count": len(cam01),
            "cam02_tiff_count": len(cam02),
            "matched_text_pairs": len(matched_keys),
            "missing_blurred": missing_blurred,
            "missing_sharp": missing_sharp,
            "missing_text_targets": missing_text_files,
            "cam01_calibration": {
                key: str(value)
                for key, value in cam01_calibration.items()
            },
            "cam02_calibration": {
                key: str(value)
                for key, value in cam02_calibration.items()
            },
            "representative_tiffs": representative_info,
            "errors": font_errors,
        }

        all_errors.extend(
            [f"{font}: {error}" for error in font_errors]
        )
        print()

    report["all_checks_passed"] = not all_errors
    report_path = RESULTS_DIR / "dataset_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    if all_errors:
        print("DATASET CHECK FAILED")
        for error in all_errors:
            print(f"  - {error}")
        print(f"\nDetailed report: {report_path}")
        sys.exit(1)

    print("DATASET CHECK PASSED")
    print("Expected result: 100 Times + 100 Verdana = 200 pairs.")
    print(f"Detailed report: {report_path}")


if __name__ == "__main__":
    main()