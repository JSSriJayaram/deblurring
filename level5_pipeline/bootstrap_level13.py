"""Independent level13 TRAIN pipeline; official 10-14 captures remain TEST."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CODE=ROOT/'level13'; CODE.mkdir(exist_ok=True)
names=[p for p in (ROOT/'level10').glob('*.py') if p.name!='review_validation.py']
def convert(text):
    for a,b in [('level10','level13'),('level_10','level_13'),('Level10','Level13'),('LEVEL-10','LEVEL-13'),('level-10','level-13'),('Level-10','Level-13'),('Level 10','Level 13'),('level 10','level 13'),('step10','step13'),('step_10','step_13'),('Step_10','Step_13'),('level=10','level=13'),('20261005','20261008'),('manual_seed(1010)','manual_seed(1013)'),('seed(1010)','seed(1013)')]: text=text.replace(a,b)
    return text
for source in names:
    dest=CODE/convert(source.name)
    if dest.exists(): raise RuntimeError(f'Preserving existing code: {dest}')
    dest.write_text(convert(source.read_text(encoding='utf-8')),encoding='utf-8')
(CODE/'README.md').write_text('Level 13 uses HDC2021_step_13.zip as its training corpus, split into 160 TRAIN / 20 validation / 20 internal test captures. Official steps 10-14 are external TEST only. Camera model and synthetic photographed glyph geometry are fitted using TRAIN; validation chooses models and settings. All original level5/9/10/11 models and results remain preserved.\n',encoding='utf-8')
print('Created',CODE)
