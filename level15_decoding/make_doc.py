import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
D = Path(__file__).parent; S = json.load(open(D / 'kaggle_out/decode2_level15/SUMMARY.json'))
# ---- flow diagram ----
f, ax = plt.subplots(figsize=(12, 3.6)); ax.axis('off'); ax.set_xlim(0, 12); ax.set_ylim(0, 3.6)
boxes = [(0.1, 'Blurred photo\n(level 15)'), (1.75, 'U-Net\n+ diffusion'), (3.4, 'Split into\n3 lines'), (5.05, 'CRNN + Mamba\nOCR (CTC)'),
         (6.7, 'Beam search\n~80 candidate\nlines'), (8.35, 'Score each:\nOCR prob +\nphysics fit'), (10.0, 'Best line\n-> text')]
for x, t in boxes:
    ax.add_patch(FancyBboxPatch((x, 1.2), 1.5, 1.3, boxstyle='round,pad=0.05', fc='#E8F1EF', ec='#2E6F6A', lw=1.6)); ax.text(x + 0.75, 1.85, t, ha='center', va='center', fontsize=10)
for (x, _), (x2, _) in zip(boxes, boxes[1:]): ax.annotate('', (x2 - 0.02, 1.85), (x + 1.55, 1.85), arrowprops=dict(arrowstyle='->', lw=1.4))
ax.add_patch(FancyBboxPatch((6.7, 0.05), 3.15, 0.75, boxstyle='round,pad=0.05', fc='#FFF4D6', ec='#D99A00', lw=1.4))
ax.text(8.27, 0.42, 'physics fit: render candidate -> blur with OUR kernel\n-> compare with the real blurred photo', ha='center', va='center', fontsize=9)
ax.annotate('', (9.1, 1.18), (9.1, 0.82), arrowprops=dict(arrowstyle='->', lw=1.2, color='#D99A00'))
plt.tight_layout(); plt.savefig(D / 'flow.png', dpi=220); plt.close()

doc = Document(); st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(11)
def para(t, b=False, i=False):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = b; r.italic = i; return p
def bullets(xs):
    for x in xs: doc.add_paragraph(x, style='List Bullet')
def table(rows):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Light Grid Accent 1'
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v)
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(10); run.bold = i == 0
    doc.add_paragraph()
def pc(x): return f'{100 * x:.1f}%'
doc.add_heading('Level 15: reading restored text better (decoding after deblurring)', 0)
para('HDC 2021, level 15, 40 official test images (20 Times, 20 Verdana). Pass rule: OCR character accuracy >= 70%. All numbers are from our Kaggle runs (notebook: hdc2021-level15-physics-decoding, versions 2 and 4).', i=True)

doc.add_heading('1. The problem', 1)
para('At level 15 our U-Net restores the image (PSNR about 13 -> 22 dB), but the letters are still soft, so the OCR misreads many characters: character accuracy is about 57-60%, below the 70% pass mark. Earlier analysis at level 17 showed the remaining error is close to the camera noise floor, so another deblurring network alone is unlikely to fix it.')
para('Idea: improve the READING step instead. The current OCR reads greedily (best character at each position, one at a time). We instead (a) generate many alternative readings of each line and (b) pick the one that is best supported both by the OCR and by our physics forward model.')

doc.add_heading('2. Pipeline', 1)
doc.add_picture(str(D / 'flow.png'), width=Inches(6.5)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
table([['Step', 'What it does', 'Why'],
       ['1. Restore', 'U-Net (level-15 model) and U-Net + diffusion (1 step, 4 seeds averaged)', 'diffusion sharpens letter edges; we read both versions'],
       ['2. Segment', 'split the restored page into its 3 text lines', 'OCR works line by line'],
       ['3. OCR', 'our CRNN (BiLSTM) and Mamba recognisers, trained with CTC', 'two different models make different mistakes'],
       ['4. Beam search', 'CTC prefix beam search (width 32): keeps the 20 most likely texts per line per model; ~80 unique candidates per line', 'greedy decoding gives only ONE guess; beam gives alternatives'],
       ['5a. OCR score', 'exact CTC log-probability of each candidate under both OCR models (summed)', 'how strongly the OCR believes the candidate'],
       ['5b. Physics score', 'render candidate in the calibrated font/size/position -> blur with our learned 701x701 kernel -> compare with the real blurred photo (best shift, best ink scale; relative squared error)', 'uses the measured camera physics: the true text must explain the photo'],
       ['6. Choose', 'score = physics error - lambda x OCR log-probability; lambda chosen on 20 VALIDATION images only', 'combines both kinds of evidence; test set never used for tuning']])

doc.add_heading('3. Key ideas explained', 1)
doc.add_heading('CTC and beam search', 2)
para('The OCR outputs, for each of ~150 thin vertical strips of a line, a probability for every character or "blank". Many strip-paths collapse to the same text (e.g. "aa-a-b" and "a--ab-" both read "aab"). Greedy decoding takes the top symbol per strip. Beam search keeps the 32 best partial texts at every strip and merges paths that give the same text, so it finds texts whose TOTAL probability is high, and returns a ranked list of alternatives. The exact probability of any given text is computed with the CTC forward algorithm (dynamic programming).')
doc.add_heading('Physics re-ranking (analysis by synthesis)', 2)
para('For a candidate line we synthesise what the camera would have recorded: draw the text with the font geometry measured from training photos, blur it with our fitted kernel, place it at the measured line position (searching small shifts), fit the ink darkness, and measure the remaining error against the real photo. The other two lines are drawn with their current best reading so their blur tails are accounted for. The candidate with the smallest error is the one that best explains the photo.')
doc.add_heading('Why tune on validation', 2)
para('lambda (how much to trust OCR vs physics) is chosen on 20 validation images from the training set, then frozen and applied once to the 40 test images. This avoids "tuning on the test set", which would make the result look better than it really is.')

doc.add_heading('4. Results (40 official test images)', 1)
t, tt, tv, v = S['test_all'], S['test_Times'], S['test_Verdana'], S['val_all']
rows = [['Method', 'All', 'Times', 'Verdana']]
for k, name in [('greedy_crnn_unet', 'Greedy CRNN on U-Net (previous)'), ('greedy_crnn_diffusion', 'Greedy CRNN on U-Net + diffusion'),
                ('greedy_mamba_diffusion', 'Greedy Mamba on U-Net + diffusion'), ('physics_rerank', 'Physics re-rank of candidates'),
                ('ocr_rerank', 'OCR re-rank (CRNN + Mamba probability)'), ('combined_val_tuned', f"Combined, lambda = {S['chosen_lambda']} (chosen on validation)")]:
    rows.append([name, pc(t[k]), pc(tt[k]), pc(tv[k])])
table(rows)
para('Earlier run (version 2, U-Net only, no diffusion): greedy CRNN 59.9%, beam search 59.9%, physics re-rank 63.4%, physics + free local letter search 42.9%.')
doc.add_heading('What the numbers say', 2)
bullets([f"Diffusion helps reading: greedy CRNN {pc(t['greedy_crnn_unet'])} -> {pc(t['greedy_crnn_diffusion'])}.",
         f"Re-ranking candidates from both OCR models on both restored versions gives the best test score: {pc(t['ocr_rerank'])} (+{100 * (t['ocr_rerank'] - t['greedy_crnn_unet']):.1f} points).",
         f"Verdana passes the 70% rule at level 15: {pc(tv['ocr_rerank'])} (OCR re-rank) / {pc(tv['combined_val_tuned'])} (validation-tuned combined). Times stays near {pc(tt['ocr_rerank'])}.",
         'Physics re-ranking helped in the first run (+3.5 points) but is weaker when the candidate pool is larger (see section 5).',
         'Free local search (editing letters to fit the photo) failed badly (42.9%): it fits camera noise, not text. Physics must CHOOSE between OCR proposals, not invent text.'])

doc.add_heading('5. Findings and limitations (honest)', 1)
bullets([f"Candidate pool is the bottleneck: the true line is among the ~80 candidates for only {pc(t['truth_in_pool'])} of test lines (vs {pc(v['truth_in_pool'])} on validation). Re-ranking can only pick what the OCR proposes.",
         f"Validation vs test gap: the same pipeline scores {pc(v['combined_val_tuned'])} on validation but {pc(t['combined_val_tuned'])} on test. Likely causes to check: validation photos seen during OCR/diffusion training (leakage), the test set's own calibration photos, or text size/geometry differences.",
         'Physics score has a length bias: candidates with extra characters add ink and can fit blurred regions better (example below). A per-character penalty or length prior is needed.'])
para('Example (test image times_0003, line 3). Truth: PCvvSUB2ZN.', b=True)
table([['Reading', 'Text', 'Edit distance to truth', 'OCR log-prob (higher = more likely)', 'Physics error (lower = better fit)'],
       ['Greedy CRNN (diffusion)', 'PCvv6kzZN', '4', '-', '-'],
       ['OCR re-rank winner', 'PCvvSk2ZN', '2', '-10.3', '0.306'],
       ['Alternative', 'PCvvSlk2ZN', '-', '-10.5', '0.264'],
       ['Alternative', 'PCvvS1k2ZN', '-', '-13.6', '0.225 (best physics fit, but wrong)']])
para('Re-ranking halves the errors on this line (4 -> 2). The candidate with the best physics fit is longer and wrong, which shows the length bias.')

doc.add_heading('6. Next steps', 1)
bullets(['Explain the validation/test gap (leakage check, calibration, geometry) before further tuning.',
         'Fix the physics length bias (per-character penalty, normalise by ink amount).',
         'Dynamic-programming decoder: blur only couples neighbouring letters (kernel ~700 px, letter ~150 px), so the whole line can be decoded letter by letter like Viterbi, with cost = physics mismatch + lambda x OCR cost. This can find the true line even when the OCR never proposed it.',
         'Fine-tune the CRNN on restored level 15-19 outputs so the candidate pool contains the truth more often.'])
doc.add_heading('7. Files', 1)
bullets(['code/hdc2021-level15-physics-decoding.py: the full Kaggle script (restore, beam search, CTC scoring, physics scoring, validation tuning).',
         'kaggle_out/decode2_level15/SUMMARY.json: all numbers above; features.json: every candidate with its OCR and physics scores; log.txt: per-image log.'])
out = D / 'Level15_Decoding_Explained.docx'; doc.save(out); print(out)
