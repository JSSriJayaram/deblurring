"""Create an isolated level-10 adaptation of the corrected level-11 pipeline."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CODE=ROOT/'level10'; CODE.mkdir(exist_ok=True)
mapping=[('level11_v5_capture_glyphs','level10'),('level_11_v5_capture_glyphs','level_10'),('level_11_audit','level_10'),('level_11_v3_width','level_10'),('level11_v3_width','level10'),('level_11_v2','level_10'),('level11_complete','level10_complete'),('Level11','Level10'),('level11','level10'),('level_11','level_10'),('step11','step10'),('Step_11','Step_10'),('LEVEL 11','LEVEL 10'),('Level-11','Level-10')]

def convert(text):
    for old,new in mapping: text=text.replace(old,new)
    return text

files=['04_forward_operator_level11.py','05_train_forward_model_level11.py','09_unet_level11.py','10_pretrain_text_only_level11.py','11_finetune_level11.py','07_synthetic_text_dataset_level11.py','synthetic_data.py','legacy_renderer.py','meaningful_text.py','matched_text.py','stroke_loss.py','build_capture_glyphs.py','capture_renderer.py','verify_capture_glyphs.py','flat_backgrounds.py','run_config.py']
for name in files:
    target=CODE/convert(name)
    if target.exists(): raise RuntimeError(f'Refusing to overwrite {target}')
    target.write_text(convert((ROOT/'level11_v5_capture_glyphs'/name).read_text(encoding='utf-8')),encoding='utf-8')
for name in ['calibrate_geometry.py','width_renderer.py']:
    (CODE/name).write_text(convert((ROOT/'level11_v3_width'/name).read_text(encoding='utf-8')),encoding='utf-8')
(CODE/'README.md').write_text('Level 10 uses independent raw data, training/validation/test splits, blur calibration, glyph geometry, captured training glyphs, backgrounds, models and camera-style results. Transfer weights from adjacent levels are initialization candidates only. External test datasets remain excluded from fitting.\n',encoding='utf-8')
print('Created',CODE)
