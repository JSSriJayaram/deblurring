import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
D = Path(__file__).parent; R = json.load(open(D / 'results_all.json'))
PAD = {L: R.get(f'{L}_pad') for L in (5, 9)}
TEAL, GOLD, DARK, GREY = RGBColor(0x2E, 0x6F, 0x6A), RGBColor(0xD9, 0x9A, 0x00), RGBColor(0x1F, 0x1A, 0x1C), RGBColor(0x5B, 0x5B, 0x66)
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5); B = p.slide_layouts[6]
def text(s, t, x, y, w, h, size=18, bold=False, color=DARK, font='Calibri'):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(t if isinstance(t, list) else [t]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); r = para.add_run(); r.text = line
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = font; para.space_after = Pt(8)
    return tb
def title(s, t, sub=None):
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, p.slide_width, Inches(0.12)); bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    text(s, t, 0.6, 0.35, 12, 0.8, 32, True, DARK, 'Cambria')
    if sub: text(s, sub, 0.6, 1.1, 12, 0.5, 16, False, GREY)
def table(s, rows, x, y, w, colw=None, size=14):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.42 * len(rows))).table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v) or " "; para = c.text_frame.paragraphs[0]; para.runs[0].font.size = Pt(size); para.runs[0].font.bold = i == 0 or str(v).startswith('*')
            if str(v).startswith('*'): para.runs[0].text = str(v)[1:]
            c.fill.solid(); c.fill.fore_color.rgb = TEAL if i == 0 else (RGBColor(0xF3, 0xF6, 0xF5) if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
            if i == 0: para.runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    if colw:
        for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)
def f(d, k): return f"{d[k]:.2f}" if 'psnr' in k else f"{100 * d[k]:.1f}%"

s = p.slides.add_slide(B); title(s, 'Power-of-2 input size: does it help the U-Net?', "Supervisor's suggestion, tested on HDC levels 5, 9 and 13")
text(s, ['Question: resize the U-Net input to power-of-2 dimensions for better output?',
         'Answer from 3 levels x 40 official test images: resizing to 1024 x 2048 makes results slightly worse (-0.7 to -0.9 dB PSNR).',
         'Follow-up: padding to 1472 x 2368 keeps clean halving without losing detail.'], 0.8, 2.2, 11.5, 3, 22)

s = p.slides.add_slide(B); title(s, 'What we changed and what we kept fixed')
table(s, [['', 'Current', 'Power of 2', 'Padding (follow-up)'],
          ['U-Net input size', '1460 x 2360', '1024 x 2048 (resized)', '1472 x 2368 (zero border)'],
          ['How output returns to 1460 x 2360', 'none needed', 'bilinear upsample', 'crop the border'],
          ['Fine detail', 'kept', 'shrunk ~30% / 13%', 'kept'],
          ['Halving inside U-Net (x5)', 'needs small interpolation', 'exact', 'exact'],
          ['Forward model, 4000 synthetic + 40 fine-tune epochs, seed', 'same', 'same', 'same'],
          ['Scored on', '40 official test pairs', 'same', 'same']], 0.6, 1.6, 12.1, [4.3, 2.4, 2.7, 2.7], 15)
text(s, 'Why it might help: the U-Net halves the image 5 times; 1460 and 2360 do not divide evenly, so skip connections need a small resize. Power-of-2 sizes divide exactly.', 0.6, 5.3, 12, 1.2, 16, False, GREY)

s = p.slides.add_slide(B); title(s, 'Results: neither power of 2 nor padding beats the current input', '40 official test images per level; OCR error = Tesseract character error rate')
rows = [['Level', 'Version', 'PSNR (dB)', 'OCR error', 'Times', 'Verdana']]
for L in (5, 9, 13):
    for v, name in [('current', 'current 1460x2360'), ('pow2', 'power of 2 1024x2048')] + ([('pad', 'padding 1472x2368')] if f'{L}_pad' in R else []):
        d = R[f'{L}_{v}']; rows.append([str(L), name, ('*' if v == 'current' else '') + f(d, 'psnr_restored'), f(d, 'cer_restored'), f(d['per_font']['Times'], 'cer_restored'), f(d['per_font']['Verdana'], 'cer_restored')])
table(s, rows, 0.6, 1.7, 7.4, [0.8, 2.3, 1.2, 1.1, 1.0, 1.0], 13)
s.shapes.add_picture(str(D / 'chart_pow2.png'), Inches(8.2), Inches(1.9), width=Inches(4.9))
if not any(PAD.values()): text(s, 'Padding runs for levels 5 and 9 are training; numbers will be added here.', 8.2, 4.4, 4.9, 1, 13, False, GREY)

s = p.slides.add_slide(B); title(s, 'What it looks like: level 13, same test images')
s.shapes.add_picture(str(D / 'crops_level13.png'), Inches(0.5), Inches(1.4), width=Inches(12.3))
text(s, 'Power of 2 makes thin Times strokes rougher and broken; Verdana changes less. Matches the numbers: Times OCR error 58.2% -> 61.9%.', 0.6, 6.4, 12, 0.8, 15, False, GREY)

s = p.slides.add_slide(B); title(s, 'Why it got worse, and conclusion')
text(s, ['Shrinking 1460 x 2360 to 1024 x 2048 removes stroke detail before the network sees it; upsampling the output back cannot recover it.',
         'The benefit (exact halving) is small: our U-Net already aligns skip connections with a tiny interpolation.',
         'Damage grows with blur level: OCR error +0.1 (L5), +2.3 (L9), +3.6 points (L13); Times suffers more than Verdana (thinner strokes).',
         'Padding to 1472 x 2368 (exact halving, no detail lost) did not help either: L5 22.85 dB, L9 20.16 dB, OCR error unchanged or worse.',
         'Seed check (level 5, current input, 3 seeds): PSNR 24.20 / 24.36 / 24.22 dB (spread 0.16 dB); OCR error 19.5 / 19.9 / 21.1%. So the PSNR drops (-0.7 dB power of 2, -1.35 dB padding) are real; OCR differences at level 5 are within noise.',
         'Decision: keep the original 1460 x 2360 input; both variants are reliably worse in PSNR.'], 0.8, 1.6, 11.8, 5, 20)
out = D / 'PowerOf2_Input_Experiment.pptx'; p.save(out); print(out)
