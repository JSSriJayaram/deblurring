import json, sys
from pathlib import Path
sys.path.insert(0, '/Users/apple/Documents/final/pow2_experiment')
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
F = Path('/Users/apple/Documents/final'); D = Path(__file__).parent
TEAL, GOLD, DARK, GREY = RGBColor(0x2E, 0x6F, 0x6A), RGBColor(0xD9, 0x9A, 0x00), RGBColor(0x1F, 0x1A, 0x1C), RGBColor(0x5B, 0x5B, 0x66)
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5); B = p.slide_layouts[6]
def text(s, t, x, y, w, h, size=18, bold=False, color=DARK, font='Calibri'):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(t if isinstance(t, list) else [t]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); r = para.add_run(); r.text = line
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = font; para.space_after = Pt(8)
def title(s, t, sub=None):
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, p.slide_width, Inches(0.12)); bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    text(s, t, 0.6, 0.35, 12.2, 0.8, 30, True, DARK, 'Cambria')
    if sub: text(s, sub, 0.6, 1.05, 12, 0.5, 16, False, GREY)
def table(s, rows, x, y, w, colw=None, size=14):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.4 * len(rows))).table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); bold = str(v).startswith('*'); c.text = (str(v)[1:] if bold else str(v)) or ' '
            run = c.text_frame.paragraphs[0].runs[0]; run.font.size = Pt(size); run.font.bold = i == 0 or bold
            c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else (RGBColor(0xF3, 0xF6, 0xF5) if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
            if i == 0: run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    if colw:
        for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)
def pic(s, path, x, y, w=None, h=None): s.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w) if w else None, height=Inches(h) if h else None)
def slide(t, sub=None): s = p.slides.add_slide(B); title(s, t, sub); return s
pc = lambda v: f'{100 * v:.1f}%'
# 1 title
s = p.slides.add_slide(B); bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, p.slide_width, Inches(7.5)); bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
text(s, 'Work since the last review', 0.8, 2.3, 11.5, 1.2, 44, True, RGBColor(0xFF, 0xFF, 0xFF), 'Cambria')
text(s, ['Recognition-aware blind deblurring of HDC2021 text images', 'Team 48  |  physics-informed U-Net + diffusion + our own OCR'], 0.8, 3.6, 11.5, 1.5, 20, False, RGBColor(0xE8, 0xF0, 0xEF))
# 2 overview
s = slide('Seven pieces of work, all scored on the official 40 test images per level')
table(s, [['#', 'Work', 'Main result'],
          ['1', 'Intermediate outputs for all 20 levels (Word report)', 'every stage of the pipeline visualised; distortion table'],
          ['2', 'Power-of-2 / padding input (supervisor suggestion)', 'not better: -0.7 to -0.9 dB; seed noise only 0.16 dB'],
          ['3', 'Level 15 decoding: beam search + OCR / physics re-ranking', 'test accuracy 56.6% -> 63.6%'],
          ['4', 'Level 15 validation-vs-test gap analysis', 'cause is the test capture session, not leakage'],
          ['5', 'Recognition-aware (CTC) loss for the U-Net', 'no gain over a fair control (honest negative)'],
          ['6', 'OCR fine-tuned on restored levels 15-19', '*+7 to +18 points; level 17 now passes (70.3%)'],
          ['7', 'Language prior: length decoder + English LM on synthetic text', '*LM +6 to +9 points on meaningful text']], 0.6, 1.6, 12.1, [0.5, 6.0, 5.6], 15)
# 3 internals
s = slide('1. Intermediate outputs for all levels', 'HDC_UNet_Diffusion_Internals_All_Levels.docx: ~30 figures per level')
ov = F / 'HDC_review_results/09_internals/ALL_LEVELS_overview.png'
if ov.exists(): pic(s, ov, 0.6, 1.6, h=5.0)
text(s, ['For each level: blurred input -> background removal -> undistortion -> encoder 1-4 activations -> bottleneck -> decoder -> output -> diffusion residual.',
         'Distortion a, b and kernel sum fitted independently per level; they follow a smooth trend (kernel sum 0.996 at L0 -> 0.27 at L19).',
         'Explains the "white" look: after background subtraction, paper is ~0 and ink is negative; display stretch makes it look white.'], 7.4, 1.7, 5.4, 5, 15)
# 4 pow2
R = json.load(open(F / 'pow2_experiment/results_all.json'))
s = slide('2. Power-of-2 input size (supervisor suggestion)', 'Same recipe and seed; only the U-Net input size changes')
rows = [['Level', 'Current 1460x2360', 'Power of 2 1024x2048', 'Padding 1472x2368']]
for L in (5, 9, 13):
    c, q = R[f'{L}_current'], R[f'{L}_pow2']; pd = R.get(f'{L}_pad')
    rows.append([str(L), f"*{c['psnr_restored']:.2f} dB / {pc(c['cer_restored'])}", f"{q['psnr_restored']:.2f} dB / {pc(q['cer_restored'])}", f"{pd['psnr_restored']:.2f} dB / {pc(pd['cer_restored'])}" if pd else '-'])
table(s, rows, 0.6, 1.7, 7.6, [0.9, 2.3, 2.3, 2.1], 14)
pic(s, F / 'pow2_experiment/chart_pow2.png', 8.4, 1.6, w=4.6)
text(s, ['PSNR / Tesseract character error. Resizing loses fine stroke detail; padding keeps detail but changes the border statistics.',
         'Seed check at level 5 (3 seeds): 24.20 / 24.36 / 24.22 dB, spread 0.16 dB, so the 0.7-0.9 dB drops are real.',
         'Conclusion: keep native resolution; the U-Net already handles odd sizes with a small interpolation in the skip connections.'], 0.6, 4.3, 7.6, 3, 15)
# 4b pow2 intermediate outputs, level 9
G9 = F / 'pow2_experiment' / 'fig9' / 'out' / 'figs'
s = slide('Level 9 intermediate outputs: native vs power-of-2 vs padding', 'Same official test photo through each trained model; rows = input-size variant')
pic(s, G9 / 'L9_times_1_pipeline.png', 0.4, 1.45, w=12.5)
text(s, ['Power of 2: the undistorted image is shrunk to 1024x2048 (column 3), the U-Net works there, then the output is enlarged back. Padding: 12 x 8 empty pixels are added at the bottom/right so the size divides by 32, then cut off again.',
         'Over all 40 test photos: native 21.36 dB / CRNN 97.7%, power of 2 20.56 dB / 97.1%, padding 20.17 dB / 96.5%.'], 0.5, 6.1, 12.3, 1.3, 13)
s = slide('Level 9 zoom: where the power-of-2 model loses detail', 'Same crop of the final image; title shows what our OCR reads')
pic(s, G9 / 'L9_times_2_zoom_ocr.png', 0.4, 1.7, w=12.5)
text(s, ['Truth "xkvumuQDPW". Native and padding read it correctly; power of 2 reads "xkvurQDPW": the thin gaps between the m/u stems are lost when the image is shrunk to 70% and enlarged again.',
         'Padding keeps full resolution, so strokes survive; its loss is small and comes from the artificial border (see activations).'], 0.5, 5.0, 12.3, 1.8, 15)
s = slide('Level 9 U-Net activations for the three input sizes', 'Strongest channel at encoder 1, 2, 4, bottleneck and decoder 1 (feature-map size in brackets)')
pic(s, G9 / 'L9_times_3_activations.png', 0.4, 1.45, w=12.5)
text(s, ['Power of 2: every feature map is 30% smaller, so each stroke covers fewer pixels from the first layer on. Padding: bright spots at the padded corner (e4, bottleneck) show the network reacting to the fake border.'], 0.5, 6.15, 12.3, 1.2, 13)
# 5 level15 decoding
S = json.load(open(F / 'level15_decoding/kaggle_out/decode2_level15/SUMMARY.json'))
s = slide('3. Level 15: smarter decoding of the OCR output', 'CTC prefix beam search -> 80 candidates per line -> re-rank (OCR score + physics score)')
pic(s, F / 'level15_decoding/flow.png', 0.6, 1.6, w=6.4)
ta = S['test_all']
table(s, [['Decoder (40 test images)', 'All', 'Times', 'Verdana'],
          ['Greedy CRNN on U-Net output', pc(ta['greedy_crnn_unet']), pc(S['test_Times']['greedy_crnn_unet']), pc(S['test_Verdana']['greedy_crnn_unet'])],
          ['Greedy CRNN on diffusion output', pc(ta['greedy_crnn_diffusion']), pc(S['test_Times']['greedy_crnn_diffusion']), pc(S['test_Verdana']['greedy_crnn_diffusion'])],
          ['Physics re-rank (render + blur + compare)', pc(ta['physics_rerank']), pc(S['test_Times']['physics_rerank']), pc(S['test_Verdana']['physics_rerank'])],
          ['*OCR re-rank (CRNN + Mamba)', '*' + pc(ta['ocr_rerank']), pc(S['test_Times']['ocr_rerank']), '*' + pc(S['test_Verdana']['ocr_rerank'])]], 7.2, 1.7, 5.7, [2.9, 0.9, 0.9, 1.0], 13)
text(s, ['Physics score = render a candidate text, blur it with our fitted kernel, compare with the real photo.',
         'Verdana passes 70% (72.6%). Problem found: the true line is among candidates only 8% of the time on test vs 82% on validation, which led to work item 4.'], 7.2, 4.4, 5.7, 3, 14)
# 6 gap
s = slide('4. Why is level 15 test so much worse than validation?', 'Validation reads 90%, test 63% with the same model')
pic(s, D / 'c_gap.png', 0.5, 1.6, w=6.2); pic(s, D / 'c_scale.png', 6.9, 1.6, w=6.0)
text(s, ['Checked: text size and line positions (same within 2 px), sharp calibration photos (identical), data leakage (none; val = held-out training photos).',
         'Found: test blurred photos have ~20% more contrast/spread and a darker blurred calibration photo -> a different capture session.',
         'Tried test-time rescaling of the input (right): no gain, so it is not a simple gain change. The fix has to come from the recogniser (item 6).'], 0.6, 5.4, 12.2, 2, 14)
# 7 recog loss
s = slide('5. Recognition-aware loss for the U-Net (CTC through a frozen OCR)', 'loss = L1 + 0.1 MSE + beta * CTC(CRNN(U-Net output), true text); model picked by validation OCR')
o = {b: json.load(open(next((F / 'level15_gap').glob(f'{d}/**/RESULTS.json')))) for b, d in [('0', 'o_b0'), ('0.01', 'bout'), ('0.05', 'o_b005')]}
rows = [['Level 15 fine-tune', 'Test CRNN acc', 'Test PSNR', 'Test Tesseract error', 'Val CRNN acc']]
for b in ['0', '0.01', '0.05']:
    t, v = o[b]['external_test_40'], o[b]['validation']
    rows.append([('beta = 0 (control: same training, no CTC)' if b == '0' else f'beta = {b}'), pc(t['crnn_acc']), f"{t['psnr_restored']:.2f} dB", pc(t['cer_restored']), pc(v['crnn_acc'])])
table(s, rows, 0.6, 1.8, 12.1, [4.6, 1.9, 1.7, 2.2, 1.7], 15)
text(s, ['The CTC term trained well (loss 0.49 -> 0.01) but test accuracy is the same as the control (60.7%).',
         'Honest conclusion: making the U-Net "read-aware" does not transfer to the differently-captured test photos. The gain over the old model comes from extra fine-tuning with OCR-based selection, not from the CTC term.',
         'Lesson for the report: always run a control with the same training budget.'], 0.6, 4.0, 12.1, 3, 16)
# 8 OCR fine-tune
q = json.load(open(F / 'ocr_ft/out/ocr_ft.json'))
s = slide('6. Fine-tuning our OCR on restored levels 15-19', '2,670 restored training lines + 534 sharp lines (rehearsal); model chosen on restored validation photos')
pic(s, D / 'c_ocr_ft.png', 0.4, 1.6, w=7.4)
rows = [['Level', 'Before', 'After', 'Times', 'Verdana']]
for L in ['15', '16', '17', '18', '19']:
    a = q['test_after'][L]; rows.append([L, pc(q['test_before'][L]['all']), ('*' if a['all'] >= 0.7 else '') + pc(a['all']), pc(a['Times']), pc(a['Verdana'])])
table(s, rows, 8.0, 1.8, 4.9, [0.8, 1.0, 1.0, 1.0, 1.1], 14)
text(s, ['Biggest single improvement since the review.', 'Level 17 crosses the 70% pass mark; level 15 Verdana 72.9%.', 'Why it works: the old OCR was trained on level-12 style output; it had never seen the specific artefacts of levels 15-19.'], 8.0, 4.4, 4.9, 3, 14)
# 9 length prior + LM
lp = json.load(open(F / 'nlp_len/out/lenprior.json'))['results']; m = json.load(open(F / 'meaningful_text/out2/meaningful.json'))
s = slide('7a. Language prior on the real HDC text', 'HDC text is random characters (entropy 5.79 of max 5.83 bits): no words to exploit, but 94% of lines are 10 characters')
rows = [['Level', 'Greedy (fine-tuned OCR)', '+ length-constrained decoding']]
for L in ['15', '16', '17', '18', '19']: rows.append([L, pc(lp[L]['crnn_finetuned/greedy']), pc(lp[L]['crnn_finetuned/length_prior'])])
table(s, rows, 0.6, 1.9, 7.2, [1.0, 3.0, 3.2], 15)
text(s, ['Exact Viterbi search for the best string with exactly n characters (checked against brute force on 600 cases), weighted by the length distribution of the training texts.',
         'Small gain (+0.3 to +0.7 points at 15-17): the fine-tuned OCR already gets most lengths right. On the original OCR it was +1.3 to +2.7.',
         'Accuracy here is scored without spaces, so numbers differ slightly from slide 6.'], 8.1, 1.9, 4.8, 5, 14)
s = slide('7b. Meaningful text: synthesize -> blur -> deblur -> read with a language model', 'English lines from Project Gutenberg in the HDC layout; blurred with each level\'s fitted forward model + noise')
pic(s, F / 'meaningful_text/out2/L17_meaningful_test_0.png', 0.6, 1.6, w=7.0); text(s, 'Level 17: sharp | blurred (our forward model) | U-Net output', 0.6, 3.1, 7, 0.4, 12, False, GREY)
pic(s, F / 'meaningful_text/out2/L19_meaningful_test_0.png', 0.6, 3.5, w=7.0); text(s, 'Level 19: same text', 0.6, 5.0, 7, 0.4, 12, False, GREY)
ex = m['examples']['17'][2:4] + m['examples']['15'][:1]
table(s, [['Truth', 'OCR alone', 'OCR + language model']] + [[e['truth'], e['greedy'], e['lm']] for e in ex], 0.6, 5.4, 7.0, [2.4, 2.3, 2.3], 11)
pic(s, D / 'c_lm.png', 7.8, 1.5, w=5.2)
r = m['results']; text(s, [f"English text: LM adds +{100*(r['15']['meaningful_test']['lm']-r['15']['meaningful_test']['greedy']):.1f} (L15) to +{100*(r['19']['meaningful_test']['lm']-r['19']['meaningful_test']['greedy']):.1f} (L19) points.",
                           'Random text (control): the LM slightly hurts (-2 to -4). It only helps when the text has language structure, so it cannot be used on the HDC benchmark itself, but would help on real documents.'], 7.8, 5.2, 5.3, 2.3, 13)

# ---- intermediate outputs of the new work ----
IM = F / 'intermediate_new/out/figs'; II = json.load(open(F / 'intermediate_new/out/intermediate.json'))
s = slide('Meaningful text: OCR readings at every level', 'Truth vs fine-tuned OCR alone vs OCR + language model (unseen book, Jane Austen "Emma")')
rows = [['Level', 'Truth', 'OCR alone', 'OCR + language model']]
for L in ['15', '16', '17', '18', '19']:
    for e in m['examples'][L][2:4]: rows.append([L, e['truth'], e['greedy'], e['lm']])
table(s, rows, 0.5, 1.6, 12.3, [0.8, 3.7, 3.9, 3.9], 12)
text(s, 'Accuracy over 40 such images per level: ' + ', '.join(f"L{L} {pc(r[L]['meaningful_test']['greedy'])} -> {pc(r[L]['meaningful_test']['lm'])}" for L in ['15', '16', '17', '18', '19']), 0.5, 6.6, 12.3, 0.7, 13, True, TEAL)
for L in ['15', '17', '19']:
    s = slide(f'Intermediate outputs, level {L}: meaningful text, synthesize -> blur -> deblur', 'Our fitted forward model makes the blurred image; the level U-Net restores it')
    pic(s, IM / f'L{L}_syn_1_pipeline.png', 0.4, 1.5, w=12.5)
    s = slide(f'Intermediate outputs, level {L}: meaningful text, OCR stage', 'Line crops -> CRNN per-column character probabilities -> greedy / language-model decoding')
    pic(s, IM / f'L{L}_syn_3_ocr_ctc.png', 0.4, 1.5, w=12.5)
    s = slide(f'Intermediate outputs, level {L}: U-Net activations (meaningful text)', 'Most active 4 channels of each encoder / bottleneck / decoder stage')
    pic(s, IM / f'L{L}_syn_2_unet_activations.png', 0.3, 1.5, w=12.7)
for L in ['15', '17', '19']:
    t = II[f'L{L}_real']
    s = slide(f'Intermediate outputs, level {L}: official test photo', 'Photo -> remove calibration -> undistort -> U-Net -> final image, compared with ground truth')
    pic(s, IM / f'L{L}_real_1_pipeline.png', 0.4, 1.5, w=12.5)
    s = slide(f'Intermediate outputs, level {L}: OCR on the official test photo', 'truth: ' + ' / '.join(t['truth']) + '   |   original: ' + ' / '.join(t['original CRNN']) + '   |   fine-tuned: ' + ' / '.join(t['fine-tuned CRNN (L15-19)']))
    pic(s, IM / f'L{L}_real_3_ocr_ctc.png', 0.4, 1.6, w=12.5)
    s = slide(f'Intermediate outputs, level {L}: U-Net activations (official test photo)')
    pic(s, IM / f'L{L}_real_2_unet_activations.png', 0.3, 1.5, w=12.7)
# test-time CV ablation
s = slide('Test-time CV methods on levels 15-19 (literature-based ablation)', 'Same U-Net + fine-tuned OCR; settings chosen on validation only; 40 official test images per level')
cv = {}
for d in ['out_15-17', 'out_18-19']: cv.update(json.load(open(F / 'cv_tta' / d / 'cvx.json')))
rows = [['Level', 'Base', 'Flip ensemble', 'Data-consistency refine', 'TTT reblur only (50 steps)', 'TTT + anchor (picked on val)']]
for L in ['15', '16', '17', '18', '19']:
    t = cv[L]['test']; a = lambda k: f"{t[k]['acc']*100:.1f}% / {t[k]['psnr']:.2f}"
    rows.append([L, a('base'), a('ens'), a('dc_mu0.1'), a('ttt_K50_mu0.0'), a('ttt_K25_mu0.5')])
table(s, rows, 0.6, 1.6, 12.1, [0.8, 1.9, 1.9, 2.3, 2.6, 2.6], 13)
text(s, ['Sources: flip self-ensemble; plug-and-play data consistency (Zhang et al. 2020); test-time training on a reblur loss (Clean Images are Hard to Reblur, 2021; DIP-style TTA, Hu et al. 2025). Cells: OCR accuracy / PSNR dB.',
         'Flips collapse accuracy: the U-Net learned a text-orientation prior. Reblur-only TTT drifts with more steps: at this blur many sharp images reblur to the same photo.',
         'Anchored TTT and data-consistency change <= 0.7 points: the output already fits the forward model, and what is missing lies in the blur null space.',
         'Conclusion: further gains must come from priors (recogniser, language), not from more physics at test time.'], 0.6, 4.25, 12.1, 3, 14)
# 10 summary
s = slide('Summary and next steps')
table(s, [['Level', 'At last review', 'Now (best honest test result)', 'Pass (70%)?'],
          ['15', '56.6% (greedy)', '67.4% greedy / Verdana 72.9%', 'Verdana yes'],
          ['16', '79.3%', '80.8%', '*yes'],
          ['17', '55.2%', '70.3%', '*yes (new)'],
          ['18', '31.8%', '49.5%', 'no'],
          ['19', '13.2%', '28.9%', 'no']], 0.6, 1.5, 8.0, [0.9, 2.0, 3.4, 1.7], 15)
text(s, ['What worked: adapting the recogniser to the restored images; re-ranking OCR candidates; a language model when text is meaningful.',
         'What did not: power-of-2 resizing, padding, input rescaling, CTC loss on the U-Net, test-time flips / data-consistency / test-time training (all checked against controls).',
         'Next: combine fine-tuned OCR with the level-15 re-ranking; fine-tune the U-Net + OCR jointly on 17-19; write up the negative results as ablations.'], 8.9, 1.5, 4.1, 5.5, 14)
p.save(D / 'Post_Review_Work.pptx'); print('saved')
