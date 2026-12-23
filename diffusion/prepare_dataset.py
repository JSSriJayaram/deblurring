"""
Build the level_{N}/blurred + level_{N}/focused layout that dataset.py
(HDCDiffusionDataset) expects, from either of two source shapes:

  --mode raw   A raw HDC2021_step{N}.zip (or an already-extracted copy of
               one), structured exactly like the calibration-rig dumps:

                   step{N}/Times/CAM01/focusStep_{N}_timesR_..._sample_*.tif   (sharp ref)
                   step{N}/Times/CAM02/focusStep_{N}_timesR_..._sample_*.tif   (defocused)
                   step{N}/Times/CAM0X/focusStep_{N}_..._sample_*.txt         (GT text label)
                   step{N}/Times/CAM0X/focusStep_{N}_PSF.tif                  (measured PSF)
                   step{N}/Times/CAM0X/focusStep_{N}_LSF_X.tif / _LSF_Y.tif
                   step{N}/Verdana/...                                       (same, other font)

               CAM01 = in-focus reference -> "focused". CAM02 = the
               deliberately defocused capture -> "blurred". Font is already
               baked into the filename (timesR / verdana), so Times and
               Verdana flatten into the same output dir with no collisions.

  --mode flat  An existing *processed* dataset that already has flat
               blurred/ and focused/ dirs holding files from several levels
               together (the shape /kaggle/input/.../hdc-dataset/steps_0_to_4
               uses) -- we just filter by level (parsed the same way the
               existing notebook does: int(filename.split('_')[1])) and
               symlink the matching files into level_{N}/blurred|focused.

Usage:
    python prepare_dataset.py --mode raw  --src /path/to/HDC2021_step5.zip \
        --level 5 --out_root /kaggle/working/data
    python prepare_dataset.py --mode flat --src /kaggle/input/datasets/srijayaram/hdc-dataset/steps_0_to_4 \
        --level 4 --out_root /kaggle/working/data
"""
import argparse
import os
import shutil
import zipfile


def _link_or_copy(src, dst):
    """Returns True if dst was newly created, False if it already existed
    (e.g. the same label filename showing up under both CAM01 and CAM02)."""
    if os.path.exists(dst):
        return False
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy(src, dst)
    return True


def build_raw(src, level, out_root):
    """Handles two source shapes seen in practice:
      - raw calibration-rig zips: step{N}/{Times,Verdana}/CAM01|CAM02/...
      - already-merged Kaggle datasets (e.g. hdc-dataset-5to9):
        steps_X_to_Y/CAM01_focused|CAM02_blurred/... (no per-font nesting,
        font is already baked into each filename)
    Rather than assume a fixed nesting depth, this walks the whole source
    tree and matches on *any* directory whose name starts with 'CAM01' or
    'CAM02', wherever it sits -- covers both shapes (and any font-folder
    depth) with one pass.
    """
    out_blur = os.path.join(out_root, f'level_{level}', 'blurred')
    out_foc = os.path.join(out_root, f'level_{level}', 'focused')
    out_lbl = os.path.join(out_root, f'level_{level}', 'labels')
    out_calib = os.path.join(out_root, f'level_{level}', 'calib')
    for d in (out_blur, out_foc, out_lbl, out_calib):
        os.makedirs(d, exist_ok=True)

    if os.path.isfile(src) and src.endswith('.zip'):
        extract_dir = os.path.join(out_root, f'_raw_step{level}')
        if not os.path.isdir(extract_dir):
            print(f'extracting {src} -> {extract_dir} ...')
            with zipfile.ZipFile(src) as zf:
                zf.extractall(extract_dir)
        src_root = extract_dir
    else:
        src_root = src

    n_blur = n_foc = n_lbl = n_calib = 0
    for root, dirs, files in os.walk(src_root):
        base = os.path.basename(root)
        if base.startswith('CAM01'):
            out_img_dir, which = out_foc, 'foc'
        elif base.startswith('CAM02'):
            out_img_dir, which = out_blur, 'blur'
        else:
            continue

        # tag calib/label files with whatever distinguishes this source
        # (font name if present one level up, else just the cam folder name)
        parent = os.path.basename(os.path.dirname(root))
        tag = parent if parent and parent != os.path.basename(src_root) else base

        for f in sorted(files):
            if f'focusStep_{level}_' not in f:
                continue  # skip files from other levels if folder mixes them
            src_f = os.path.join(root, f)
            if f.endswith('.tif') and '_sample_' in f:
                if _link_or_copy(src_f, os.path.join(out_img_dir, f)):
                    if which == 'blur':
                        n_blur += 1
                    else:
                        n_foc += 1
            elif f.endswith('.txt') and '_sample_' in f:
                if _link_or_copy(src_f, os.path.join(out_lbl, f)):
                    n_lbl += 1
            elif f.endswith('.tif') and ('_PSF' in f or '_LSF_' in f):
                if _link_or_copy(src_f, os.path.join(out_calib, f'{tag}_{base}_{f}')):
                    n_calib += 1

    print(f'level {level}: {n_blur} blurred, {n_foc} focused, {n_lbl} labels, {n_calib} calib files')
    assert n_blur == n_foc and n_blur > 0, (
        f'blurred/focused count mismatch ({n_blur} vs {n_foc}) -- '
        f'check that {src_root} actually contains CAM01*/CAM02* folders with level-{level} files'
    )
    return out_blur, out_foc


def build_flat(src, level, out_root):
    blurred_src = os.path.join(src, 'blurred')
    focused_src = os.path.join(src, 'focused')
    out_blur = os.path.join(out_root, f'level_{level}', 'blurred')
    out_foc = os.path.join(out_root, f'level_{level}', 'focused')
    os.makedirs(out_blur, exist_ok=True)
    os.makedirs(out_foc, exist_ok=True)

    n = 0
    files = sorted(f for f in os.listdir(blurred_src) if f.endswith('.tif'))
    for f in files:
        try:
            lvl = int(f.split('_')[1])
        except (IndexError, ValueError):
            continue
        if lvl != level:
            continue
        bp = os.path.join(blurred_src, f)
        fp = os.path.join(focused_src, f)
        if not os.path.exists(fp):
            continue
        _link_or_copy(bp, os.path.join(out_blur, f))
        _link_or_copy(fp, os.path.join(out_foc, f))
        n += 1

    print(f'level {level}: {n} pairs linked from {src}')
    assert n > 0, f'no level-{level} pairs found under {src}'
    return out_blur, out_foc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['raw', 'flat'], required=True)
    p.add_argument('--src', required=True)
    p.add_argument('--level', type=int, required=True)
    p.add_argument('--out_root', required=True)
    args = p.parse_args()

    if args.mode == 'raw':
        build_raw(args.src, args.level, args.out_root)
    else:
        build_flat(args.src, args.level, args.out_root)


if __name__ == '__main__':
    main()
