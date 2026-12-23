import json, sys, numpy as np, os
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches as I, Pt
from pptx.dml.color import RGBColor as C
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
B = Path('/Users/apple/Documents/final/blind'); D = B / 'slides'; J = lambda f: json.load(open(B / f)); mean = lambda g, k: 100 * float(np.mean([r[k] for r in g]))
T, A, G = '#2E6F6A', '#C77700', '#9AA5A4'; plt.rcParams.update({'font.size': 14, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'Arial'})
b2, nc, psf, kc, ug = J('out_blind2/blind2.json'), J('out_nocal/nocal.json')['rows'], J('task3_psf_check/psf_check.json'), J('task2_kernel_check/kernel_check.json'), J('out_check/univ_hdc.json')
by = lambda rows, L: [r for r in rows if r['level'] == L]; LV = range(16)
blind = [mean(by(b2['rows'], L), 'none_acc') if L < 10 else mean(by(nc, L), 'acc') for L in LV]; orc = [mean(by(b2['rows'], L), 'oracle_acc') for L in LV]; old = [mean(by(b2['rows'], L), 'none_acc') for L in LV]; gen = [mean(by(ug, L), 'acc4') for L in LV]
def save(f, n): f.tight_layout(); f.savefig(D / n, dpi=170); plt.close(f)
f, a = plt.subplots(figsize=(7.2, 4.8)); m = [r['r_measured'] for r in psf]; a.plot(range(20), m, 'o-', color=G, ms=9, lw=2, label='real blur, measured from HDC line photos'); a.plot(range(20), [r['r_blind'] for r in psf], 'D', color=T, ms=6, label='our estimate, from blurred text only'); a.set_xlabel('HDC level'); a.set_ylabel('blur radius (px)'); a.set_xticks(range(0, 20, 2)); a.legend(frameon=False); save(f, 'c_psf.png')
f, a = plt.subplots(figsize=(11.8, 4.5)); x = np.arange(16); a.bar(x - .2, orc, .38, color=G, label='level and calibration photo given (earlier models)'); a.bar(x + .2, blind, .38, color=T, label='nothing given: level estimated, no calibration photo'); a.axhline(70, color='#B3261E', ls='--', lw=1.5); a.text(15.7, 68, '70%\npass', color='#B3261E', fontsize=13, va='center'); a.set_xticks(x); a.set_xlabel('HDC level'); a.set_ylabel('OCR accuracy (%)'); a.set_xlim(-1, 15.6); a.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1), ncol=2); save(f, 'c_level.png')
z = b2['zoom']; f, ax = plt.subplots(1, 5, figsize=(12.4, 3.9), sharey=True)
for a, L in zip(ax, (3, 7, 9, 12, 15)):
    S = [.5, .75, 1, 1.25, 1.5]; q = lambda k: [max(0, mean([r for r in z if r['level'] == L and r['s'] == s], k)) for s in S]; a.plot(S, q('naive_acc'), 'o--', color=G, label='no zoom correction'); a.plot(S, q('scale_aware_acc'), 'o-', color=T, lw=2.5, label='zoom estimated and corrected'); a.set_title(f'Level {L}'); a.set_xlabel('zoom'); a.set_ylim(0, 104); a.set_xticks(S); a.set_xticklabels(['0.5', '', '1', '', '1.5'])
ax[0].set_ylabel('OCR accuracy (%)'); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(.5, 1.06)); f.tight_layout(); f.savefig(D / 'c_zoom.png', dpi=170, bbox_inches='tight'); plt.close(f)
v3 = J('out_univ3/universal.json') if (B / 'out_univ3/universal.json').exists() else None
ex = np.load(B / 'task2_kernel_check/examples.npz'); f, ax = plt.subplots(2, 4, figsize=(11, 5.9))
for a, (n, t, w) in zip(ax.T, (('disk_r40', 'disk, r = 40', 60), ('disk_r120', 'disk, r = 120', 160), ('HDC_level_7_kernel', 'HDC level 7', 110), ('HDC_level_15_kernel', 'HDC level 15', 230))):
    for k in (0, 1): a[k].imshow(ex[n][k][350 - w:351 + w, 350 - w:351 + w], cmap='inferno', vmax=np.percentile(ex[n][k][ex[n][k] > 0], 99)); a[k].set_xticks([]); a[k].set_yticks([])
    a[0].set_title(t)
ax[0, 0].set_ylabel('true kernel'); ax[1, 0].set_ylabel('our estimate'); save(f, 'c_kernel.png')
rgb = lambda h: C.from_string(h.strip('#')); INK = '#1F1A1C'
p = Presentation(); p.slide_width, p.slide_height = I(13.333), I(7.5)
def tx(s, t, x, y, w, h, z=20, b=False, c=INK, fn='Calibri', al=None):
    q = s.shapes.add_textbox(I(x), I(y), I(w), I(h)).text_frame; q.word_wrap = True
    for i, l in enumerate(t if isinstance(t, list) else [t]):
        g = q.paragraphs[0] if i == 0 else q.add_paragraph(); g.space_after = Pt(9); g.alignment = al
        for j, part in enumerate(l.split('**')): r = g.add_run(); r.text = part; r.font.size = Pt(z); r.font.bold = b or j % 2 == 1; r.font.color.rgb = rgb(c); r.font.name = fn
def sl(t, note):
    s = p.slides.add_slide(p.slide_layouts[5]); q = s.shapes.title; q.left, q.top, q.width, q.height = I(.6), I(.35), I(12.1), I(1.05); q.text_frame.word_wrap = True; q.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE; q.text = t; g = q.text_frame.paragraphs[0]; g.alignment = PP_ALIGN.LEFT; g.font.size = Pt(29); g.font.bold = True; g.font.name = 'Cambria'; g.font.color.rgb = rgb(T); s.notes_slide.notes_text_frame.text = note; N.append((t, note)); return s
def pc(s, f, x, y, w): return s.shapes.add_picture(str(f), I(x), I(y), width=I(w))
def tb(s, rows, x, y, cw, z=17, rh=.5):
    t = s.shapes.add_table(len(rows), len(cw), I(x), I(y), I(sum(cw)), I(rh * len(rows))).table
    for j, w in enumerate(cw): t.columns[j].width = I(w)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.vertical_anchor = MSO_ANCHOR.MIDDLE; c.fill.solid(); c.fill.fore_color.rgb = rgb(T if i == 0 else '#F1F5F4' if i % 2 else '#FFFFFF'); u = c.text_frame.paragraphs[0].add_run(); u.text = str(v); u.font.size = Pt(z); u.font.bold = i == 0; u.font.color.rgb = rgb('#FFFFFF' if i == 0 else INK); u.font.name = 'Calibri'
N = []
s = p.slides.add_slide(p.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(T)
tx(s, 'Deblurring a photo when nothing about its blur is known', .9, 2.2, 11.4, 1.7, 42, True, '#FFFFFF', 'Cambria'); tx(s, 'Level, blur kernel and zoom estimated from the photo itself. Team 48, HDC2021 text deblurring', .9, 4.3, 11.4, 1, 22, c='#E3EFED')
s = sl('What was asked, and where it stands', 'We were asked for five things. Go row by row. Say clearly that all HDC numbers are on the official test photos, which were never used for training.')
tb(s, [['Asked for', 'Result'], ['Any photo from levels 0-15, level unknown: estimate it and deblur', f'{np.mean([r["none_acc"] for r in b2["rows"] if r["level"] < 10] + [r["acc"] for r in nc]) * 100:.1f}% OCR accuracy over 640 test photos; every level passes 70%'], ['Blur with a known kernel, then recover the kernel', 'Radius within 2 px on ideal disks of 10-240 px; 2-7% low on real HDC kernels'], ['Estimate the PSF of any blurred photo', 'Within 4% of the real, photographed blur at levels 6-19'], ['Photos at different zooms', '89% or more up to level 9; 38-81% at levels 12-15'], ['Generalise to other documents', 'V3ROW']], .6, 1.7, [5.6, 6.5], 18, .8)
s = sl('The method: estimate the blur first, then deblur with the matching network', 'Walk through the boxes. The only input is the blurred photo. The blur of an out-of-focus lens is a disk, so one number, its radius, describes it. That radius also tells us the level.')
bx = [('Blurred photo', 'nothing else is given'), ('Blur radius', 'rings in the frequency spectrum'), ('Level', 'nearest known radius'), ('Background', 'lens shading fitted on the paper'), ('U-Net', 'network of that level'), ('OCR', 'reads the text')]
for i, (h, d) in enumerate(bx):
    x = .6 + i * 2.06; q = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, I(x), I(1.8), I(1.75), I(1.5)); q.fill.solid(); q.fill.fore_color.rgb = rgb('#E6F0EE' if 0 < i < 4 else '#F4F4F2'); q.line.color.rgb = rgb(T); f_ = q.text_frame; f_.word_wrap = True; f_.vertical_anchor = MSO_ANCHOR.MIDDLE
    for k, (v, z_) in enumerate(((h, 17), (d, 13))): g = f_.paragraphs[0] if k == 0 else f_.add_paragraph(); g.alignment = PP_ALIGN.CENTER; r = g.add_run(); r.text = v; r.font.size = Pt(z_); r.font.bold = k == 0; r.font.color.rgb = rgb(INK); r.font.name = 'Calibri'
    if i: c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x - .31), I(2.55), I(x), I(2.55)); c.line.color.rgb = rgb(T); c.line.width = Pt(2); from lxml import etree; ln = c.line._get_or_add_ln(); etree.SubElement(ln, '{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd', type='triangle')
tx(s, ['**Why a disk?** An out-of-focus lens spreads every point into a flat disk. More defocus gives a bigger disk.', '**How is its radius found?** Blurring by a disk removes certain frequencies, leaving dark rings in the spectrum. The ring spacing depends only on the radius, so we search for the radius that fits best.', '**How does that give the level?** Each HDC level has its own radius: about 22 px at level 3, 70 px at level 9, 110 px at level 15.'], .6, 3.8, 12, 3.2, 20)
s = sl('Kernel estimation: when we know the true kernel, we recover it', 'We blur sharp photos with a kernel we choose, add noise, then estimate it. The picture uses the sharp and blurred pair and recovers the whole kernel. The table is the harder test: only the blurred photo is used, and only the radius is estimated. The real HDC kernels come out 2 to 7 percent low because they are not perfect disks. At level 19 the test failed on 2 of 5 images.')
pc(s, D / 'c_kernel.png', .5, 1.6, 7.3); kk = {r['kernel']: r for r in kc}
tb(s, [['Known kernel', 'True r', 'Blind r']] + [[n.replace(' kernel', '').replace('disk r=', 'Disk '), f"{kk[n]['r_true']:g}", f"{kk[n]['r_blind_mean']:.1f}"] for n in ('disk r=10', 'disk r=40', 'disk r=120', 'disk r=240', 'HDC level 3 kernel', 'HDC level 7 kernel', 'HDC level 12 kernel', 'HDC level 15 kernel')], 8.1, 1.7, [2.3, 1.1, 1.2], 16, .44); tx(s, 'Blind r uses only the blurred photo (mean of 5 scenes, noise added). Radii in pixels.', 8.1, 5.9, 4.7, .9, 15, c='#555555')
s = sl('PSF estimation: our radius matches the blur HDC actually photographed', 'HDC photographed one black dot at every level. Out of focus it becomes a disk: that is the real PSF. The green circle was computed only from blurred text photos, never from this dot. It lands on the edge of the real disk.')
from PIL import Image; im = Image.open(B / 'task3_psf_check/psf_check.png'); im.crop((0, 0, im.width, 345)).save(D / 'c_dots.png'); pc(s, D / 'c_dots.png', .5, 1.8, 12.3); tx(s, ['**Dark disk:** a photographed black dot, spread out by the lens (the true PSF).', '**Green circle:** our estimate from blurred text photos alone.'], .6, 4.7, 12, 1.5, 22)
s = sl('The PSF estimate stays within 4% from level 6 to level 19', 'The grey points are measured from HDC line photos, the green ones are our blind estimates. Be open about light blur: at levels 0 to 4 we are 12 to 43 percent low, but that is only 1 to 6 pixels.')
pc(s, D / 'c_psf.png', .5, 1.6, 7.4); tb(s, [['Level', 'Real r', 'Ours', 'Error']] + [[L, f"{psf[L]['r_measured']:.1f}", f"{psf[L]['r_blind']:.1f}", f"{psf[L]['error_pct']:+.0f}%"] for L in (1, 3, 5, 7, 9, 12, 15, 17, 19)], 8.3, 1.7, [.95, 1.1, 1.1, 1.1], 16, .44); tx(s, 'Levels 0-4: 12-43% low, which is 1-6 px.', 8.3, 6.25, 4.5, .6, 15, c='#555555')
s = sl('Level unknown, no calibration photo: every level from 0 to 15 passes', 'Each test photo goes in without its level. Grey bars are our earlier models with the true level and the calibration photo given. Green bars get nothing. At levels 10 to 15 the networks were retrained on training photos with the background estimated from the photo itself. The estimated level was more than one level off for only 3 of 640 photos.')
pc(s, D / 'c_level.png', .6, 1.5, 12); tx(s, f'40 official test photos per level. Average: {np.mean(blind):.1f}% with nothing given, against {np.mean(orc):.1f}% for the earlier models with everything given. The level is exact for 68% of photos and within one level for 637 of 640.', .6, 6.3, 12.1, .9, 17)
s = sl('A level 15 photo, deblurred with nothing but the photo itself', 'Show this one slowly. Left is what the camera saw. The system worked out the level on its own. Point out the mistakes too: H was read as Id, T as I, and s9 as xJ.')
im = Image.open(B / 'out_nocal/figs/nocal_L15_Times.png'); im.crop((0, 21, im.width, im.height)).save(D / 'c_l15.png'); pc(s, D / 'c_l15.png', .4, 2.2, 12.5)
for x, t in ((.4, 'Blurred photo (the only input)'), (4.6, 'Our output'), (8.8, 'Sharp photo, for comparison')): tx(s, t, x, 1.65, 4.1, .5, 18, True, al=PP_ALIGN.CENTER)
q = [r for r in nc if r['level'] == 15 and r['truth'].startswith('GHdGBuRe6T')][0]; tb(s, [['', 'Text'], ['True text', q['truth']], ['Our OCR', q['read']]], .6, 5.3, [2, 6.5], 18, .5); tx(s, f"Accuracy on this photo: {100 * q['acc']:.0f}%. Level 15 average: {blind[15]:.0f}%.", 9.5, 5.4, 3.3, 1.2, 18)
l15 = J('out_l15/l15.json'); md = lambda L, k: float(np.median(l15[str(L)][k]))
s = sl('Why level 15 used to fail: its test photos are blurred less than its training photos', 'This was open at the last review. The blind estimator answered it. Level 15 was trained on a blur of about 119 pixels, but its test photos have about 109, in between level 14 and 15. Training each network with some neighbouring-level photos covers the gap. We changed two things at once, the background and the neighbouring photos, so we cannot say how much each one gave.')
tb(s, [['Level', 'Training photos, blur radius', 'Test photos, blur radius']] + [[L, f"{md(L, 'train'):.0f} px", f"{md(L, 'test'):.0f} px"] for L in (12, 13, 14, 15)], .6, 1.8, [1.4, 3.4, 3.2], 19, .58); tx(s, ['**The fix:** retrain each network with the background estimated from the photo, and mix in photos of the neighbouring levels.', f'**Level 15 OCR accuracy:** {orc[15]:.0f}% before (calibration photo given), {blind[15]:.0f}% now (nothing given).', '**Checked for leaks:** none of the 720 test lines at levels 10-15 appears in the training text.'], .6, 5.0, 12, 2.2, 20)
s = sl('Zoomed photos: estimate the zoom, undo it, then deblur', 'Zoom changes both the letter size and the blur size, so the networks see something they were not trained on. We estimate zoom from line spacing, or from the three-line layout when lines merge. Limits: it assumes the HDC page layout, and this test used the calibration photo and the earlier networks. At level 12 with no zoom the correction costs accuracy, 89 to 81 percent.')
pc(s, D / 'c_zoom.png', .5, 1.6, 12.3); tx(s, 'Eight test photos per point. At level 9, zoom 1.5x goes from 11% to 89%. Levels 12-15 remain the weak part. The zoom estimate relies on the HDC page layout.', .6, 6.0, 12, 1, 18)
from v3slides import add; row = add(globals())
for q in p.slides[1].shapes:
    if q.has_table:
        for r in q.table.rows:
            for g in r.cells[1].text_frame.paragraphs:
                for u in g.runs: u.text = u.text.replace('V3ROW', row)
s = sl('What still needs work', 'End by being direct about limits. These are the next steps, in order.')
tx(s, ['**Very light blur (levels 0-4):** the radius is underestimated by a few pixels. OCR there is already 99-100%.', '**Zoom at high levels:** combine the zoom step with the new calibration-free networks, and drop the HDC layout assumption.', '**Real camera photos of documents:** scans were blurred by computer for our test. We still need documents photographed out of focus.', '**Other blur types:** the method assumes defocus. Motion blur is not covered.'], .6, 1.8, 12, 4.8, 22)
out = D / 'Blind_Deblurring_Thursday.pptx'; p.save(out); (D / 'Speaking_Notes.md').write_text('# Speaking notes\n\n' + '\n\n'.join(f'## Slide {i + 2}: {t}\n{n}' for i, (t, n) in enumerate(N))); print('slides', len(p.slides), 'blind', [round(v, 1) for v in blind], row)
