"""Collect existing experiment artifacts without changing the originals."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import html
import json
import re
import shutil
import time
import os
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Collected-Deblurring-Results'
ART = OUT / 'files'
IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp', '.svg', '.tif', '.tiff'}
DOC_EXT = {'.json', '.jsonl', '.csv', '.md', '.html', '.pdf', '.txt'}
paths = [ROOT / p for p in (ROOT / '.result_file_inventory.txt').read_text(encoding='utf-16').splitlines()]
paths = sorted(p for p in paths if p.suffix.lower() in IMAGE_EXT | DOC_EXT and p.name != '.result_file_inventory.txt')
OUT.mkdir(exist_ok=True)
total_bytes = sum(p.stat().st_size for p in paths)
assert shutil.disk_usage(ROOT).free > 2_000_000_000, 'Insufficient free disk space.'
records = []
started = last = time.monotonic()
copied_bytes = 0
def copy_artifact(source):
    rel = source.relative_to(ROOT)
    dest = ART / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = source.stat().st_size
    if not dest.exists() or dest.stat().st_size != size:
        # A stopped copy can leave a partial destination; overwrite only that
        # task-owned file, then link the existing result image on the same drive.
        if dest.exists():
            dest.unlink()
        if source.suffix.lower() in IMAGE_EXT:
            shutil.copyfile(source, dest)
        else:
            shutil.copyfile(source, dest)
    if dest.stat().st_size != size:
        raise RuntimeError(f'Copy size mismatch: {rel}')
    kind = 'image' if source.suffix.lower() in IMAGE_EXT else ('json' if source.suffix.lower() in {'.json', '.jsonl'} else 'report_or_support')
    storage = 'hard_link' if os.path.samefile(source, dest) else 'independent_copy'
    return {'type': kind, 'source': str(source), 'collected_path': 'files/' + rel.as_posix(), 'bytes': size, 'storage': storage}

with ThreadPoolExecutor(max_workers=1) as pool:
    for i, row in enumerate(pool.map(copy_artifact, paths), 1):
        records.append(row)
        copied_bytes += row['bytes']
        if time.monotonic() - last >= 15:
            print(f'Copied {i}/{len(paths)} files; {copied_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB; elapsed {time.monotonic()-started:.0f}s', flush=True)
            last = time.monotonic()

with (OUT / 'FILE_MANIFEST.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=records[0].keys())
    w.writeheader()
    w.writerows(records)

# Check every destination again, and compare content hashes across a spread of files.
for row in records:
    assert (OUT / row['collected_path']).stat().st_size == row['bytes']
hash_checks = []
sample = records[::max(1, len(records)//40)] + records[-1:]
for row in sample:
    src_hash = hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()
    dst_hash = hashlib.sha256((OUT / row['collected_path']).read_bytes()).hexdigest()
    assert src_hash == dst_hash, row['source']
    hash_checks.append({'path': row['collected_path'], 'sha256': dst_hash})

counts = Counter(r['type'] for r in records)
groups = Counter(Path(r['source']).relative_to(ROOT).parts[0] for r in records if r['type']=='image')
verification = {'file_count': len(records), 'counts': dict(counts), 'bytes': total_bytes, 'storage_counts': dict(Counter(r['storage'] for r in records)), 'image_counts_by_source_folder': dict(groups), 'all_copy_sizes_verified': True, 'sampled_sha256_checks': hash_checks, 'originals_preserved': True}
(OUT / 'COLLECTION_VERIFICATION.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')

# Summaries come directly from the saved metrics, keeping evaluation sets separate.
metric_paths = {
    5: 'diffusion/results/external_camera_calibrated/metrics.json',
    9: 'diffusion/level9/results/external_camera_calibrated/metrics.json',
    10: 'diffusion/level10/results/external_camera_calibrated/metrics.json',
    11: 'diffusion/level11_glyph_context/results/external_camera_calibrated/metrics.json',
    13: 'diffusion/level13/results/external_camera_calibrated/metrics.json',
}
summary_rows = []
for level, rel in metric_paths.items():
    data = json.loads((ROOT / rel).read_text(encoding='utf-8-sig'))
    entries = data['metrics']
    row = {'level': level, 'test_images': len(entries), 'metrics_file': 'files/' + rel}
    for model in ('baseline', 'diffusion'):
        for metric in ('psnr_db', 'cer'):
            row[f'{model}_{metric}'] = sum(x[model][metric] for x in entries) / len(entries)
    summary_rows.append(row)
with (OUT / 'FINAL_RESULTS.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    w.writeheader()
    w.writerows(summary_rows)

summary = f'''# Collected deblurring results

Collected on 2026-10-25 from `F:\\jayaram`. The supplied chat is historical project context; no training or deferred model-transfer experiment was started.

## Contents

- {counts['image']:,} result images (PNG), including restored images, comparisons, training previews, validation outputs, forward-model diagnostics and earlier/rejected trials.
- {counts['json']:,} JSON/JSONL files, including metrics, per-image results, experiment settings, selections and verification records.
- {counts['report_or_support']:,} reports and support files (Markdown, HTML, CSV, PDF and text).
- Total: {len(records):,} files, {total_bytes / 1e9:.2f} GB ({total_bytes / 1024**3:.2f} GiB).

Open [the searchable image index](IMAGE_INDEX.html) to browse all collected images. Open [the original comparison browser](files/kernel_transfer/run_20261008/gallery.html) for the real blurred/restored comparisons. [The complete review](files/kernel_transfer/run_20261008/COMPLETE_REVIEW.md) explains the findings and limitations.

Start with [the final-results overview](START_HERE.html) for the 200 selected restored images and their scores. [Per-image results CSV](FINAL_PER_IMAGE_RESULTS.csv) includes OCR text and scores.

`files/` preserves source folder paths to prevent filename collisions and keep the original gallery's relative image links working. Original file contents are unchanged. This drive does not support hard links, so collected files are independent copies. The manifest's `storage` column records file storage. Raw datasets, archives, environments, model checkpoints and NumPy arrays are excluded. Markdown links to excluded model/code/array files can still require the original project.

## Final U-Net + diffusion results

Each row is that level's own 40-image external diagnostic test. PSNR: higher is better. OCR character error: lower is better. These are saved results, not new experiments; they do not establish perfect recovery, and some individual images regress.

| Level | Images | U-Net PSNR (dB) | Hybrid PSNR (dB) | U-Net OCR error | Hybrid OCR error |
|---|---:|---:|---:|---:|---:|
'''
for r in summary_rows:
    summary += f"| {r['level']} | {r['test_images']} | {r['baseline_psnr_db']:.3f} | {r['diffusion_psnr_db']:.3f} | {100*r['baseline_cer']:.2f}% | {100*r['diffusion_cer']:.2f}% |\n"
summary += '''
For each level, the final images and per-image metrics are in the `external_camera_calibrated` folder linked below. These folders also contain baselines and comparisons, labeled in their filenames.

'''
for level, rel in metric_paths.items():
    summary += f"- [Level {level} final outputs](files/{Path(rel).parent.as_posix()}/) · [metrics JSON](files/{rel})\n"
summary += '''
## Other experiments retained

- [Kernel matrix report](files/kernel_transfer/run_20261008/RESULTS.md): 25 image-level/source-kernel combinations, three methods, 3,000 restorations. This changes kernels, not the trained model level. Additional controls and reference reblur images are diagnostic artifacts.
- [Direct level-5 diffusion](files/diffusion/direct/level5/RESULTS.md): worse than the hybrid; OCR error 25.37% versus 12.58%.
- [Level-13 Times context trial](files/diffusion/level13_times_context512/RESULTS.md): validation improved, but external OCR error rose from 27.22% to 27.65% overall. Kept as an experimental result; the original hybrid remains the default.
- [Earlier level-11 selected output](files/results/level_11_two_hour_best/README.md): an earlier internal evaluation, separate from the final 40-image external benchmark.
- The model-transfer experiment (for example, a level-5 image processed by a trained level-9 model) was deferred in the chat; kernel-transfer results must not be presented as that experiment.

## File inventory and verification

[FILE_MANIFEST.csv](FILE_MANIFEST.csv) lists every original path, collected path, type and byte size. [FINAL_RESULTS.csv](FINAL_RESULTS.csv) contains the aggregate scores calculated from the saved per-image JSON records; CER values in the CSV are fractions. [COLLECTION_VERIFICATION.json](COLLECTION_VERIFICATION.json) records all-file size checks and sampled content hashes. All copied sizes were checked; content hashes were checked on a spread of files, not every file.
'''
(OUT / 'RESULTS_SUMMARY.md').write_text(summary, encoding='utf-8')

images = [r['collected_path'] for r in records if r['type']=='image']
page = '''<!doctype html><html><meta charset="utf-8"><title>Collected result images</title>
<style>body{font:16px system-ui;margin:24px;background:#f4f5f7;color:#172235}a{color:#1459a2}input{font:inherit;padding:9px;width:min(650px,90%)}button{font:inherit;padding:8px;margin:8px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px}figure{margin:0;background:white;padding:12px;border-radius:8px}img{width:100%;height:210px;object-fit:contain}figcaption{font-size:12px;overflow-wrap:anywhere}nav{position:sticky;top:0;background:#f4f5f7;padding:10px 0}</style>
<h1>Collected deblurring images</h1><p>All generated image artifacts, including earlier trials and diagnostic figures. Filenames identify blurred inputs, references, baselines and restored outputs.</p>
<p><a href="RESULTS_SUMMARY.md">Results summary</a> · <a href="files/kernel_transfer/run_20261008/gallery.html">Original comparison browser</a> · <a href="FILE_MANIFEST.csv">Full file manifest</a></p>
<nav><input id="filter" placeholder="Filter paths: level13, deblurred, before_after, six_comparisons ..."><button id="prev">Previous</button><button id="next">Next</button><span id="status"></span></nav><div class="grid" id="grid"></div>
<script>const all=__DATA__;let page=0,filtered=all;const size=48,$=id=>document.getElementById(id);function show(){const n=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(page,n-1));$('grid').replaceChildren();for(const path of filtered.slice(page*size,(page+1)*size)){const f=document.createElement('figure'),a=document.createElement('a'),i=document.createElement('img'),c=document.createElement('figcaption');a.href=path;a.target='_blank';i.src=path;i.loading='lazy';i.alt=path;c.textContent=path;a.append(i);f.append(a,c);$('grid').append(f)}$('status').textContent=`${filtered.length.toLocaleString()} images · page ${page+1} / ${n}`;$('prev').disabled=page===0;$('next').disabled=page>=n-1}$('filter').oninput=()=>{const q=$('filter').value.toLowerCase().trim();filtered=all.filter(p=>p.toLowerCase().includes(q));page=0;show()};$('prev').onclick=()=>{page--;show()};$('next').onclick=()=>{page++;show()};show();</script></html>'''
(OUT / 'IMAGE_INDEX.html').write_text(page.replace('__DATA__', json.dumps(images).replace('</', '<\\/')), encoding='utf-8')

# Check every image referenced by the original interactive comparison browser.
gallery = ART / 'kernel_transfer/run_20261008/gallery.html'
data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', gallery.read_text(encoding='utf-8'), re.S).group(1))
missing = []
references = 0
for samples in data.values():
    for item in samples.values():
        links = [item['blur'], item['sharp']] + [method['png'] for method in item['methods'].values()]
        for link in links:
            references += 1
            if not (gallery.parent / link).is_file():
                missing.append(link)
verification['original_gallery_image_references'] = references
verification['original_gallery_missing_images'] = missing
assert not missing, f'Gallery has {len(missing)} missing image references'
(OUT / 'COLLECTION_VERIFICATION.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in verification.items() if k != 'sampled_sha256_checks'}, indent=2), flush=True)
print(f'COMPLETE: {OUT}', flush=True)
