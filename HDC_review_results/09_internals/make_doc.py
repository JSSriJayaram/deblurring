import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image
import tempfile, os
TMP = Path(tempfile.mkdtemp())
def small(p, wmax=1300):
    p = Path(p); q = TMP / (p.parent.name + '_' + p.stem + '.jpg')
    if not q.exists():
        im = Image.open(p).convert('RGB')
        if im.width > wmax: im = im.resize((wmax, round(im.height * wmax / im.width)), Image.Resampling.LANCZOS)
        im.save(q, quality=78, optimize=True)
    return q
R = Path('/Users/apple/Documents/final/HDC_review_results/09_internals')
doc = Document()
st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(11)
W = Inches(6.3)
def fig(p, cap, w=W):
    doc.add_picture(str(small(p)), width=w); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph(cap); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic = True; c.runs[0].font.size = Pt(9.5)
def para(t, b=False):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = b; return p
def table(rows):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Light Grid Accent 1'
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v)
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(9.5); run.bold = (i == 0)
    doc.add_paragraph()

doc.add_heading('HDC 2021 physics-informed U-Net: what happens inside (all 20 levels)', 0)
para('All 20 levels (0-19), Times sample 43; levels 5 and 9 first, in full detail. Every image below is a real intermediate tensor produced by our trained level-5 and level-9 models (forward model + U-Net checkpoints from best_models_20261114), extracted with PyTorch forward hooks. Nothing is drawn by hand. The same figures for all 20 levels are in the level_00 ... level_19 folders.')
doc.add_heading('Pipeline at a glance', 1)
table([['Step', 'Operation', 'Why'],
       ['P1', 'load blurred photo (1460 x 2360, 16-bit, scaled to 0-1)', 'network input before preprocessing'],
       ['P2', 'subtract psf_blurred calibration photo (training AND test)', 'removes uneven paper/lighting so only ink is left'],
       ['P3', 'undistort with the learned radial distortion', 'removes the lens bend; U-Net only sees blur + noise'],
       ['U', 'U-Net: intro pool -> 4 encoders -> bridge -> 4 decoders -> restore -> 1x1 output -> resize', 'learns to invert this exact blur'],
       ['P4', 'add psf_sharp background back', 'output looks like the sharp camera photo; fair PSNR'],
       ['T', 'training data: synthetic text blurred with our kernel + distortion + noise, then real pairs', 'unlimited matched data, then real-camera fine-tuning']])

doc.add_heading('Lens distortion and kernel strength for every level', 1)
para("The forward model is fitted separately for each level: radial distortion r' = r(1 + a r^2 + b r^4) and a 701 x 701 kernel. "
     "Values below are the stored parameters (the code multiplies them by 1000, so level 5 has a = 0.174, b = -0.230 on a radius from 0 at the centre to 1 at the edge). "
     "Although every level is fitted independently, a and b change smoothly with the focus step: a grows, b becomes more negative, and the kernel sum "
     "(the blurred camera's ink contrast) falls from about 1.0 to 0.27. A smooth trend from independent fits means the parameters describe the real lens, not noise.")
DR = [['Level', 'a', 'b', 'Kernel sum', 'PSNR blurred -> U-Net (sample 43)', 'Model']]
for L_ in range(20):
    I_ = json.load(open(R / f'level_{L_:02d}' / 'info.json')); v_ = [x for k_ in I_['distortion_params'] for x in I_['distortion_params'][k_]]
    DR.append([str(L_), f'{v_[0]:.2e}', f'{v_[1]:.2e}', f"{I_['kernel_sum']:.3f}", f"{I_['psnr_blurred']:.2f} -> {I_['psnr_unet']:.2f} dB",
               'own checkpoint' if 'own' in I_.get('model', 'own') else 'per-level bundle'])
table(DR)
fig(R / 'level_05' / '04c_same_values_three_displays.png', 'Why "blurred - psf_blurred" can look white or black: the numbers are identical (paper ~0, ink negative); only the display scale changes.', Inches(5))

for L in [5, 9] + [l for l in range(20) if l not in (5, 9)]:
    o = R / f'level_{L:02d}'; I = json.load(open(o / 'info.json')); S = I['shapes']
    doc.add_page_break(); doc.add_heading(f'Level {L}', 1)
    para(f"True text: {I['text'].replace(chr(10), ' / ')}.   PSNR blurred {I['psnr_blurred']:.2f} dB -> U-Net {I['psnr_unet']:.2f} dB.   {I['unet_params']:,} U-Net parameters. Model: {I.get('model', 'own checkpoint')}.")
    doc.add_heading('1. Preprocessing: what actually enters the U-Net', 2)
    fig(o / '01_gt_sharp.png', 'Fig. 1 - ground truth from the sharp camera (the target).')
    fig(o / '02_blurred_raw.png', 'Fig. 2 - raw blurred photo. Note the grey, uneven paper: darker corners, brighter centre.')
    fig(o / '03_psf_blurred_background.png', 'Fig. 3 - psf_blurred calibration photo: one tiny dot on the same paper, i.e. a free picture of the background.')
    fig(o / '04_blurred_minus_psf.png', 'Fig. 4 - blurred minus psf_blurred. Paper becomes ~0, ink becomes negative (display stretched, so paper shows white). The lighting variation is gone; only the blurred ink remains.')
    fig(o / '05_undistorted_unet_input.png', 'Fig. 5 - after undistortion with the learned lens model. This is exactly the 1 x 1460 x 2360 tensor fed to the U-Net.')
    fig(o / '05b_undistortion_shift.png', 'Fig. 6 - how much undistortion changed each pixel (bigger near the edges, as expected for radial distortion).')
    dp = [x for k_ in I['distortion_params'] for x in I['distortion_params'][k_]]
    fig(o / '06_learned_kernel.png', f"Fig. 7 - the learned {I['kernel_shape'][0]}x{I['kernel_shape'][1]} kernel (sum {I['kernel_sum']:.3f}) and its centre profile: a flat-topped disc, the classic defocus PSF.  Distortion parameters a = {dp[0]:.2e}, b = {dp[1]:.2e}.")
    doc.add_heading('2. How training data is synthesised', 2)
    para('600x400 canvas at intensity 220, three random 10-character lines (font size 70, ink 20), nearest-neighbour resize to 2360x1460, remap to [-0.75, 0]; blur with the learned forward model; multiply by (1 + Gaussian noise, variance 0.001). 4000 such pairs pretrain the U-Net, then it is fine-tuned on the real pairs.')
    fig(o / '30_synthetic_pair_steps.png', f"Fig. 8 - one synthetic pair built step by step with the level-{L} kernel (text: {' / '.join(I['synthetic_text'])}).", Inches(5.4))
    doc.add_heading('3. Inside the U-Net, layer by layer', 2)
    para('Each ConvBlock = (3x3 Conv -> GroupNorm -> LeakyReLU 0.1) twice. Encoders go down with 2x2 max-pool; decoders go up with a 2x2 transposed convolution and concatenate the matching encoder output (skip connection). In each figure: top-left = average |activation| over ALL channels; other panels = the 8 most active channels (all channels are learned and used; 8 are shown for readability).')
    desc = {'intro_pool': 'AvgPool 2x2: halves resolution to save memory', 'enc1': 'edges and stroke borders at 1/2 res', 'enc2': 'stroke pieces, 1/4 res',
            'enc3': 'letter parts, 1/8 res', 'enc4': 'whole letters / blur extent, 1/16 res', 'bridge': 'bottleneck 1/32 res: widest context',
            'up4': 'transposed conv: learned upsampling x2', 'dec4': 'merge with enc4 detail', 'up3': 'upsample x2', 'dec3': 'merge with enc3 detail',
            'up2': 'upsample x2', 'dec2': 'merge with enc2 detail', 'up1': 'upsample x2', 'dec1': 'merge with enc1 fine edges',
            'restore': 'transposed conv back to full size', 'output': '1x1 conv -> 1 channel: the sharp ink image'}
    table([['Stage', 'Output shape (C x H x W)', 'What it does']] + [[k, ' x '.join(map(str, S[k])), d] for k, d in desc.items()])
    for n, k in enumerate(desc, 9):
        i_ = list(desc).index(k); fig(o / f'u{i_:02d}_{k}.png', f'Fig. {n} - {k}: {desc[k]}.')
    doc.add_heading('4. Output', 2)
    fig(o / '20_unet_raw_output.png', 'U-Net prediction resized to 1460 x 2360 (still background-free).')
    fig(o / '21_final_plus_psf_sharp.png', 'Final image = prediction + psf_sharp background.')
    fig(o / '22_crop_compare.png', f"Crop: blurred vs U-Net vs ground truth (PSNR {I['psnr_blurred']:.2f} -> {I['psnr_unet']:.2f} dB).", Inches(5.6))

D = R / 'diffusion'; DI = json.load(open(D / 'info.json'))
doc.add_page_break(); doc.add_heading('Diffusion refinement: what happens inside', 1)
para('Our diffusion networks for levels 5 and 9 are stored as weights only (their model.py is not in the package), so part A uses the exact level-5 residual and cosine schedule (pure maths), and parts B and C run the trained level-12 conditional residual diffusion model, which has the same design (x0-prediction, residual / 0.25, conditioned on the blurred input and the U-Net output).')
doc.add_heading('A. Training view: forward noising', 2)
fig(D / 'A1_residual_level05.png', 'Level 5: U-Net output and the residual (sharp - U-Net)/0.25 that diffusion has to learn: thin corrections along letter edges.')
fig(D / 'A0_cosine_schedule.png', 'Cosine schedule over 1000 timesteps: how much residual (signal) and how much noise is in x_t.', Inches(5))
fig(D / 'A_forward_noising_level05.png', 'Forward process: x_t = sqrt(alpha_bar_t) * residual + sqrt(1 - alpha_bar_t) * noise.', Inches(5.2))
doc.add_heading('B. Generation view: removing noise step by step', 2)
para(f"Starting from pure noise at t = 999, the network predicts the clean residual x0, and DDIM moves to a less noisy x_t. Timesteps used: {DI['steps']}. Because the network is conditioned on the U-Net output, its first prediction is already almost final, which is why our pipeline uses a single step.")
fig(D / 'B_reverse_denoising_level12.png', 'Reverse process, level 12 model, 5 DDIM steps (left: noisy state, right: predicted clean residual).')
doc.add_heading('C. Final combination', 2)
fig(D / 'C_final_combination_level12.png', f"final = U-Net + strength x 0.25 x (mean of 4 one-step predictions). Level 12: PSNR {DI['psnr_unet']:.2f} dB (U-Net) -> {DI['psnr_final']:.2f} dB (U-Net + diffusion).", Inches(5.4))
out = Path('/Users/apple/Documents/final/HDC_UNet_Diffusion_Internals_All_Levels.docx'); doc.save(out); print(out, out.stat().st_size // 1024, 'KB')
