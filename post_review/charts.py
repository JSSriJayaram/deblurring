import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
from pathlib import Path
F = Path('/Users/apple/Documents/final'); D = Path(__file__).parent
TEAL, GOLD, GREY = '#2E6F6A', '#D99A00', '#8A8A94'
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
# 1 OCR fine-tune
o = json.load(open(F / 'ocr_ft/out/ocr_ft.json')); Ls = ['15', '16', '17', '18', '19']
b = [100 * o['test_before'][L]['all'] for L in Ls]; a = [100 * o['test_after'][L]['all'] for L in Ls]; x = np.arange(5)
fig, ax = plt.subplots(figsize=(8, 4.6)); ax.bar(x - 0.2, b, 0.4, color=GREY, label='original CRNN'); ax.bar(x + 0.2, a, 0.4, color=TEAL, label='fine-tuned on restored 15-19')
for i in range(5): ax.text(x[i] + 0.2, a[i] + 1, f'{a[i]:.1f}', ha='center', fontsize=11); ax.text(x[i] - 0.2, b[i] + 1, f'{b[i]:.1f}', ha='center', fontsize=10, color='#555')
ax.axhline(70, color=GOLD, ls='--'); ax.text(4.45, 71, 'pass 70%', color=GOLD, ha='right'); ax.set_xticks(x, [f'Level {L}' for L in Ls]); ax.set_ylabel('character accuracy (%)'); ax.set_ylim(0, 95); ax.legend(frameon=False, loc='upper right')
ax.set_title('OCR accuracy on 40 official test images'); plt.tight_layout(); plt.savefig(D / 'c_ocr_ft.png', dpi=200); plt.close()
# 2 meaningful text LM
m = json.load(open(F / 'meaningful_text/out2/meaningful.json'))['results']
fig, ax = plt.subplots(figsize=(8, 4.6)); w = 0.2
s = [(lambda L: 100 * m[L]['meaningful_test']['greedy'], GREY, 'English text, no LM'), (lambda L: 100 * m[L]['meaningful_test']['lm'], TEAL, 'English text + language model'),
     (lambda L: 100 * m[L]['random_test']['greedy'], '#C9C9CF', 'random text, no LM'), (lambda L: 100 * m[L]['random_test']['lm'], GOLD, 'random text + language model')]
for k, (fn, c, lab) in enumerate(s): ax.bar(x + (k - 1.5) * w, [fn(L) for L in Ls], w, color=c, label=lab)
ax.axhline(70, color=GOLD, ls='--', lw=1); ax.set_xticks(x, [f'Level {L}' for L in Ls]); ax.set_ylim(40, 100); ax.set_ylabel('character accuracy (%)'); ax.legend(frameon=False, fontsize=10, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12))
ax.set_title('Synthetic text: blur, deblur, read'); fig.set_size_inches(8, 5.4); plt.tight_layout(); plt.savefig(D / 'c_lm.png', dpi=200); plt.close()
# 3 val vs test gap
import glob
rows = []
for L in [5, 9, 12, 14]: rows.append((L, F / f'hdc_unet_all_levels/bundles/level_{L:02d}'))
rows += [(15, F / 'bundles/level_15_curriculum'), (16, F / 'bundles/level_16_curriculum'), (17, F / 'bundles/level_17_curriculum')]
gv = [json.load(open(p / 'validation_outputs_metrics.json'))['mean']['psnr_restored'] - json.load(open(p / 'test_outputs_metrics.json'))['mean']['psnr_restored'] for _, p in rows]
fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(range(len(rows)), gv, color=[GOLD if L == 15 else TEAL for L, _ in rows])
ax.set_xticks(range(len(rows)), [f'L{L}' for L, _ in rows]); ax.set_ylabel('validation - test PSNR (dB)'); ax.set_title('Level 15 generalises worse than its neighbours')
for i, v in enumerate(gv): ax.text(i, v + 0.05, f'{v:.1f}', ha='center')
plt.tight_layout(); plt.savefig(D / 'c_gap.png', dpi=200); plt.close()
# 4 input scaling curve
sc = json.load(open(F / 'level15_gap/sout/scale15.json'))['curve']; al = sorted(sc, key=float)
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.plot([float(k) for k in al], [100 * sc[k]['test']['acc'] for k in al], 'o-', color=TEAL, label='test OCR acc (%)')
ax2 = ax.twinx(); ax2.plot([float(k) for k in al], [sc[k]['test']['psnr'] for k in al], 's--', color=GOLD, label='test PSNR (dB)'); ax2.set_ylabel('PSNR (dB)', color=GOLD)
ax.set_xlabel('input scale factor alpha (1.0 = current)'); ax.set_ylabel('OCR accuracy (%)', color=TEAL); ax.set_title('Rescaling the test input does not help'); plt.tight_layout(); plt.savefig(D / 'c_scale.png', dpi=200); plt.close()
print('ok')
