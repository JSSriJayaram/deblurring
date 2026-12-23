from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches as I, Pt
from pptx.dml.color import RGBColor as C
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
B=Path('/Users/apple/Documents/final/blind'); T=B/'teach'
TE,AC,INK='2E6F6A','C77700','1F1A1C'
p=Presentation(); p.slide_width,p.slide_height=I(13.333),I(7.5)
def run(par,text,z,c=INK,b=False):
    for j,part in enumerate(text.split('**')):
        r=par.add_run(); r.text=part; r.font.size=Pt(z); r.font.bold=b or j%2==1; r.font.color.rgb=C.from_string(c); r.font.name='Calibri'
def tx(s,lines,x,y,w,h,z=18,c=INK,b=False,al=None):
    f=s.shapes.add_textbox(I(x),I(y),I(w),I(h)).text_frame; f.word_wrap=True
    for i,l in enumerate(lines if isinstance(lines,list) else [lines]):
        g=f.paragraphs[0] if i==0 else f.add_paragraph(); g.space_after=Pt(6); g.alignment=al; run(g,l,z,c,b)
def sl(title,tag=None,note=''):
    s=p.slides.add_slide(p.slide_layouts[6])
    bar=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,p.slide_width,I(1.0)); bar.fill.solid(); bar.fill.fore_color.rgb=C.from_string(TE); bar.line.fill.background()
    tx(s,title,.4,.12,10.6,.8,26,'FFFFFF',True)
    if tag: tx(s,tag,10.9,.25,2.3,.6,14,'E3EFED',al=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text=note; return s
def pic(s,f,x,y,w,h,label=None):
    f=Path(f); W,H=Image.open(f).size; r=min(w/W,h/H); pw,ph=W*r,H*r
    s.shapes.add_picture(str(f),I(x+(w-pw)/2),I(y+(h-ph)/2),I(pw),I(ph))
    if label:
        b=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,I(x),I(y-.02),I(1.25),I(.38)); b.fill.solid(); b.fill.fore_color.rgb=C.from_string(AC if label=='OUTPUT' else '5B6B6A'); b.line.fill.background()
        q=b.text_frame; q.paragraphs[0].alignment=PP_ALIGN.CENTER; run(q.paragraphs[0],label,12,'FFFFFF',True)
def tb(s,rows,x,y,cw,z=15,rh=.42):
    t=s.shapes.add_table(len(rows),len(cw),I(x),I(y),I(sum(cw)),I(rh*len(rows))).table
    for j,w in enumerate(cw): t.columns[j].width=I(w)
    for i,r in enumerate(rows):
        for j,v in enumerate(r):
            c=t.cell(i,j); c.vertical_anchor=MSO_ANCHOR.MIDDLE; c.fill.solid(); c.fill.fore_color.rgb=C.from_string(TE if i==0 else ('F1F5F4' if i%2 else 'FFFFFF'))
            run(c.text_frame.paragraphs[0],str(v),z,'FFFFFF' if i==0 else INK,i==0)
def box(s,lines,x,y,w,h,z=16,fill='FFF4E0'):
    b=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,I(x),I(y),I(w),I(h)); b.fill.solid(); b.fill.fore_color.rgb=C.from_string(fill); b.line.color.rgb=C.from_string(AC)
    f=b.text_frame; f.word_wrap=True; f.vertical_anchor=MSO_ANCHOR.MIDDLE
    for i,l in enumerate(lines): g=f.paragraphs[0] if i==0 else f.add_paragraph(); g.alignment=PP_ALIGN.LEFT; g.space_after=Pt(5); run(g,l,z)
D=T/'deck'; ST=T/'steps'; ON=T/'one'; SA=T/'same'
# ---------- title
s=p.slides.add_slide(p.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=C.from_string(TE)
tx(s,'Blind deblurring, explained from zero',.9,2.0,11.5,1.2,44,'FFFFFF',True)
tx(s,['From "what is a pixel" to estimating the blur, the level and the zoom of a random photo, and deblurring it.','Team 48, HDC2021 text deblurring'],.9,3.5,11.5,2,22,'E3EFED')
s=sl('Roadmap: 10 lessons, each with its input and output')
tb(s,[['#','Lesson','Input → Output'],
['1','A photo is numbers','photo → grid of 0..1 values'],
['2','Blur = averaging','sharp row → soft row'],
['3','The disk (PSF)','one dot → a disk per level'],
['4','Stripes and holes','stripes → survive / vanish / faint'],
['5','Frequency picture and rings','blurred photo → map with dark circles'],
['6','Finding the radius automatically','one blurred photo → r̂ (e.g. 67 px)'],
['7','Checking against HDC dot photos','r̂ vs measured radius, levels 0–19'],
['8','Full blind pipeline','random photo → level → deblurred text (97.1%)'],
['9','Zoomed photos','zoomed photo → zoom factor → fixed'],
['10','General document model','scans, forms, invoices → deblurred']],1.2,1.3,[.6,4.6,5.8],15,.5)
# ---------- L1
s=sl('Lesson 1: A photo is just a grid of numbers','Lesson 1','Zoom into the letter L. Each square is a pixel with one number: about 0.1 for ink, 0.8 for paper.')
pic(s,D/'f1_pixels.png',.4,1.3,12.5,4.4,'INPUT')
box(s,['**0 = black ink, 1 = white paper, in between = grey.** The computer never sees "letters", only these numbers.','HDC photos are black text on white paper, so the numbers are mostly near 0 (ink) or near 1 (paper). Real paper is about 0.8, not exactly 1.'],.6,5.9,12.1,1.3,16)
# ---------- L2
s=sl('Lesson 2: Blur = every pixel becomes the average of its neighbours','Lesson 2','Do the arithmetic live: (1+1+0)/3 = 0.67, (1+0+0)/3 = 0.33.')
pic(s,D/'f2_row.png',.4,1.25,7.4,2.6)
box(s,['**Rule:** new pixel = average of the pixels around it.','(1+1+0)/3 = **0.67**,  (1+0+0)/3 = **0.33**','The sudden 1 → 0 edge becomes a soft 1 → 0.67 → 0.33 → 0.'],8.0,1.35,4.9,2.4,15)
pic(s,D/'f2_blur2d.png',.4,4.1,12.5,2.6)
tx(s,'Averaging over a bigger area = more blur. Level 0 averages a few pixels, level 9 about 70 px around each pixel, level 15 about 110 px.',.6,6.75,12,.6,15,AC,True)
# ---------- L3
s=sl('Lesson 3: Why the averaging area is a disk','Lesson 3','The sensor cuts the cone of light from a round lens, so each point lands as a filled circle. That shape is the kernel (PSF).')
pic(s,D/'f3_cone.png',.4,1.2,7.6,3.1)
box(s,['**Kernel / PSF** = the shape we average over.','Out of focus → the sensor cuts the light cone → a **filled circle**.','More defocus → **bigger disk** → higher level.','Street lights in a blurry night photo = round balls (bokeh). Same thing.'],8.2,1.3,4.7,2.9,15)
pic(s,D/'f3_dots.png',.4,4.4,12.5,2.3,'INPUT→OUT')
tx(s,'HDC photographed one tiny dot at every level. Measured radius: L0 3.5 · L3 22.5 · L7 53 · L9 69.5 · L12 92 · L15 110 · L19 207 px',.6,6.8,12.2,.6,15,AC,True)
# ---------- L4
s=sl('Lesson 4: Put the blur on stripes: survive, vanish, faint, vanish','Lesson 4','Average of 4 in a row. When the stripe period equals the window, the window always holds half white half black, so the output is flat 0.5.')
pic(s,D/'f4_stripes1d.png',.4,1.2,8.6,4.6)
box(s,['**Why stripes?** Every photo is a sum of stripe patterns (wide, medium, thin), like a song is a sum of notes.','**Wide:** the window sits inside one colour → stays → **survives**.','**Period = window:** always half white, half black → flat 0.5 → **vanishes** (a hole).','**Slightly thinner:** unequal again → **faint**.','**Bigger blur deletes wider stripes.** For a round disk: first hole at period ≈ **1.64 × radius**.'],9.2,1.25,3.8,4.6,13)
tx(s,'Next slide: the same test with the REAL level 9 kernel cut from HDC\'s dot photo.',.6,6.2,12,.5,15,AC,True)
s=sl('Lesson 4: Same test with the real level 9 kernel from HDC','Lesson 4','Top row: real dot photos. Middle: stripes. Third row: after the real level 9 blur. Bottom: the survival curve for levels 5, 9, 15.')
pic(s,T/'frequency_holes_level9.png',.3,1.1,8.4,6.3)
box(s,['**Row 1:** real HDC dot photos (L5, L9, L15) and the level 9 kernel cut from them.','**Row 2 INPUT:** stripes from wide (556 px) to thin (52 px).','**Row 3 OUTPUT:** after the real level 9 blur:','556 px → 85% (**survive**)','114 px → 5% (**hole 1**)','85 px → 10% (faint)','62 px → 4% (**hole 2**)','52 px → 8% (fainter)','**Bottom:** bigger level → holes move left (wider stripes).'],8.9,1.3,4.1,5.8,13)
# ---------- L5
s=sl('Lesson 5: The frequency picture, a map of all stripes','Lesson 5','Three rules. Distance = thinness, angle = direction, brightness = amount.')
pic(s,ST/'2_sharp_frequency.png',.4,1.3,7.6,3.6,'INPUT→OUT')
box(s,['**How to read the map:**','• each point = one stripe pattern','• **distance from centre = how thin**','• **angle = stripe direction**','• **brightness = how much of it the photo has**','Sharp text has stripes of every width → a smooth glow, **no rings**.'],8.2,1.3,4.7,3.7,15)
pic(s,ST/'1_photos.png',.4,5.2,12.5,2.0)
s=sl('Lesson 5: Why the dark ring is a circle (level 9)','Lesson 5','Bottom row: the red disk on 114 px stripes is 50/50 in every direction, so the 114 px stripes vanish in all directions, which is one fixed distance on the map, i.e. a circle.')
pic(s,ON/'level09_rings.png',.3,1.1,12.7,6.3)
s=sl('Lesson 5: Level 0, where the ring is near the edge','Lesson 5','Tiny disk deletes only very thin stripes, which sit far from the centre, so the ring is near the edge and faint. That is why L0–2 are the hardest to measure.')
pic(s,ON/'level00_rings.png',.3,1.1,12.7,6.3)
s=sl('Lesson 5: Same text, every level: rings shrink as the level grows','Lesson 5','Same sharp photo blurred with each level\'s measured disk radius. Simulated blur, real radii.')
pic(s,SA/'0_all_levels_photos.png',.3,1.15,6.4,4.4,'INPUT')
pic(s,SA/'9_all_curves.png',6.8,1.15,6.2,4.4,'OUTPUT')
tb(s,[['Level','3','5','7','9','12','15'],['Disk radius (px)','22.5','38.5','53','69.5','92','110'],['First hole (px stripes)','37','63','87','114','151','180']],.6,5.75,[2.6,1.5,1.5,1.5,1.5,1.5,1.5],14,.45)
for L,lab in [(0,'0'),(3,'3'),(9,'9'),(15,'15')]:
    s=sl(f'Lesson 5: Level {lab}, photo → frequency map → survival curve','Lesson 5','Left: input photo. Middle: map with holes in cyan. Right: survival curve with the first hole marked.')
    pic(s,SA/f'level_{L:02d}.png',.3,1.4,12.7,4.2)
    if L==0: tx(s,'At level 0 the first hole is at ~6 px stripes, finer than this shrunk teaching photo shows, so the curve has no visible dip. The ring is near the edge of the map (see the "Level 0" slide).',.6,6.9,12.2,.5,13,AC,True)
    tx(s,['**INPUT:** same sharp text blurred with the level {} disk.'.format(lab),'**OUTPUT:** the frequency map (holes = dark rings, cyan) and the curve: survive → hole → faint → hole → fainter.'],.6,5.9,12.2,1.3,16)
s=sl('Lesson 5: On real HDC text photos (no simulation)','Lesson 5','Real level 9 photo, divided by its own sharp photo. Real dips at the predicted places.')
pic(s,ST/'4_level9_frequency.png',.3,1.2,6.4,3.3,'INPUT→OUT'); pic(s,ST/'6_level9_vs_level15.png',6.8,1.2,6.2,3.3)
pic(s,ST/'7_level9_curve.png',.3,4.6,7.4,2.8,'OUTPUT')
box(s,['**Bigger blur → smaller ring.**','Level 9 ring > level 15 ring.','Measure the ring → radius → level.'],8.0,4.9,4.9,2.2,16)
# ---------- L6
s=sl('Lesson 6: Why we need "typical sharp text" (the prior)','Lesson 6','Exam analogy: a score of 40 means nothing without the student\'s usual score.')
tb(s,[['Stripe width','Wide','→','→','→','Thin'],['(A) Sharp text naturally has','100','50','20','10','5'],['(B) Blur lets through (level 9)','100%','80%','0%','30%','0%'],['(C) Blurred photo has = A × B','100','40','0','3','0'],['C ÷ A  (what we recover)','100%','80%','0%','30%','0%']],.6,1.4,[4.2,1.4,1.4,1.4,1.4,1.4],16,.55)
box(s,['**Exam story:** a mark of 40 only tells you the exam was hard if you know the student usually gets 90.','The computer sees only row C. Without row A it blames the natural downhill slope on the blur → **radius too big**.','We do not have the sharp version of a random photo, but **all printed text pages look alike in stripes**, so we average a few sharp training photos = the **prior**.','**Real proof:** with a computer-made prior, a scan blurred by r = 2 was read as **4.5**. With a prior from real scans (FUNSD training): **2.04**.'],.6,4.4,12.2,2.8,15)
s=sl('Lesson 6: Finding the radius automatically from ONE photo','Lesson 6','Map → circle-average → curve. Divide out the prior. Try every r, keep the best fit.')
pic(s,D/'f6_search.png',.3,1.2,12.7,4.3,'INPUT→OUT')
tb(s,[['Step','What the computer does'],['1','Frequency map of the blurred photo (page shading removed first)'],['2','Average around each circle → one curve (cancels noise)'],['3','Model: curve = g × typical text × disk(r) + noise'],['4','Try r = 1 … 250, fit g and noise by least squares, keep smallest error → r̂ = 67 px (true 69.5)'],['5','Nearest level in the table → level 9 → level 9 U-Net']],.6,5.5,[.8,11.4],13,.3)
s=sl('Lesson 6: Laying each guess on the real curve','Lesson 6','Only the right radius puts the predicted dips where the real dips are.')
pic(s,D/'f6_fits.png',.3,1.3,12.7,4.2,'OUTPUT')
box(s,['**Too small r** → predicted dips too far right (thin stripes).  **Too big r** → dips too far left.  **Best r = 67 px** → the dips line up. Same idea as trying on shoes until one fits.'],.6,5.8,12.2,1.2,16)
s=sl('Lesson 6: Blur with a known kernel, then estimate it back','Lesson 6','Top: true kernels. Bottom: our estimate. Table: blind radius from the blurred photo only, 5 scenes each, noise added.')
pic(s,B/'slides/c_kernel.png',.3,1.2,7.4,4.3,'OUTPUT')
tb(s,[['Known kernel','True r','Blind r'],['Disk','10','10'],['Disk','40','40'],['Disk','120','119.8'],['Disk','240','238'],['HDC level 3','20.5','19'],['HDC level 7','54.5','53'],['HDC level 12','98.5','94'],['HDC level 15','131.5','128.3']],8.0,1.3,[2.4,1.2,1.3],14,.42)
box(s,['**Honest limits:** level 19 failed on 2 of 5 images (almost no rings above noise). Full-kernel shape error 0.12–0.26 (0.53 at L19).'],.6,5.8,12.2,1.0,15)
# ---------- L7
s=sl('Lesson 7: Checking against HDC\'s real dot and line photos','Lesson 7','Dark disk = photographed dot = true PSF. Green circle = our blind estimate from text photos only.')
pic(s,B/'slides/c_dots.png',.3,1.2,12.7,3.0,'OUTPUT')
tb(s,[['Calibration sheet','What is printed','What blur turns it into'],['PSF','one tiny dot','a disk (the kernel itself)'],['LSF-X','thin vertical line','a band, width = 2 × radius'],['LSF-Y','thin horizontal line','a band, width = 2 × radius']],.6,4.4,[2.6,3.2,4.6],14,.42)
tx(s,'These show the blur directly, with no text and no guessing. That makes them the ruler (true answer).',.6,6.3,12,.6,15,AC,True)
s=sl('Lesson 7: Blind estimate vs truth, levels 0–19','Lesson 7','Within 4% from level 6 to 19. Low levels a few pixels small because the ring is faint near the edge.')
pic(s,B/'slides/c_psf.png',.3,1.2,7.0,4.8,'OUTPUT')
tb(s,[['Levels','Blind vs measured'],['L6 – L19','within 4%'],['L5','−8%'],['L3 – L4','−12 to −16%'],['L0 – L2','−18 to −43% (only 1–6 px)']],7.6,1.4,[2.2,3.2],15,.5)
box(s,['**Why low levels are worst:** tiny disk → ring near the edge, faint, mixed with noise.','**Honest note:** a first attempt measured a corner shadow by mistake; it was redone with the real dot and line photos.'],7.6,4.3,5.4,2.4,14)
# ---------- L8
s=sl('Lesson 8: The full blind pipeline','Lesson 8','Only the blurred photo goes in. Everything else is estimated.')
steps=[('Random blurred photo','nothing else given'),('① Radius r̂','frequency rings'),('② Level','table built with our own estimator'),('③ Background','smooth bowl fit, ink masked'),('④ U-Net','of that level'),('⑤ OCR','reads text')]
for i,(h,d) in enumerate(steps):
    x=.4+i*2.12; b=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,I(x),I(1.4),I(1.9),I(1.4)); b.fill.solid(); b.fill.fore_color.rgb=C.from_string('E6F0EE'); b.line.color.rgb=C.from_string(TE)
    f=b.text_frame; f.word_wrap=True; f.vertical_anchor=MSO_ANCHOR.MIDDLE
    for k,(v,z) in enumerate(((h,15),(d,12))): g=f.paragraphs[0] if k==0 else f.add_paragraph(); g.alignment=PP_ALIGN.CENTER; run(g,v,z,b=k==0)
box(s,['**② Why build the table with our own estimator?** It is a little low at small levels. Running the same estimator on training photos of every level makes the bias cancel (a scale that reads 2 kg low is still fair if everything is weighed on it). Compare by ratio (log), not pixels.','**③ Background:** corners are darker (vignetting). Fit paper = a + b·d² + c·d⁴ (+ tilt), only darker outwards; hide the ink (widened by r̂); repeat. Photo − bowl = text only. No calibration photo needed.','**④ Levels 10–15 retrained** on photos cleaned this new way, plus 60 neighbour-level photos, best epoch on validation.'],.4,3.1,12.5,3.9,14)
for L in (3,9,12,15):
    s=sl(f'Lesson 8: Real test photo, level {L}, fully blind','Lesson 8','Left to right: input, estimated background, photo minus background with blind radius and level, our deblurred output with OCR, ground truth.')
    pic(s,B/f'out_blind2/figs/blind_none_L{L:02d}.png',.2,1.4,12.9,3.4)
    tb(s,[['INPUT','estimated background','photo − background, r̂ → level','OUTPUT: deblurred + OCR','ground truth']],.3,5.0,[2.5,2.5,2.6,2.6,2.5],13,.45)
    box(s,['**1** the test photo, level NOT told  →  **2** page shading fitted on the paper (no calibration photo)  →  **3** shading removed; radius estimated from the rings, level looked up (see the small title)  →  **4** that level\'s U-Net output and what OCR read  →  **5** the real sharp photo, for comparison only.'],.4,5.7,12.5,1.3,14)
s=sl('Lesson 8: Result on all 640 HDC test photos (levels 0–15)','Lesson 8','Fully blind 97.1% vs the earlier told-the-level pipeline 94.7%.')
pic(s,B/'slides/c_level.png',.3,1.2,8.4,3.6,'OUTPUT')
tb(s,[['Levels','Fully blind accuracy'],['L0 – L9','97 – 100%'],['L10','97.6%'],['L11','97.1%'],['L12','93.6%'],['L13','91.4%'],['L14','94.1%'],['L15','86.4%'],['Average','97.1%']],8.9,1.2,[2.0,2.1],14,.4)
box(s,['Level exactly right: **68.4%**; right or next-door: **637 / 640**. Neighbour levels have nearly the same blur, so the U-Net still works.','**Leak check:** 0 of 720 test lines appear in training text; 0 identical photos.'],.4,5.0,8.3,1.9,14)
s=sl('Lesson 8: Why level 15 was hard, and what fixed it','Lesson 8','Training photos about 119 px of blur, test photos about 109 px. Neighbour-level photos taught a range of blur sizes.')
pic(s,B/'slides/c_l15.png',.3,1.2,6.6,4.2,'OUTPUT')
pic(s,B/'out_nocal/figs/nocal_L15_Times.png',7.0,1.6,6.0,3.8)
tx(s,'Real level 15 test photo: INPUT  |  retrained model OUTPUT  |  ground truth',7.0,1.2,6,.4,12,AC,True)
box(s,['Level 15 with the old model, even when told the level: **52.6%**.  Training blur ≈ **119 px**, test blur ≈ **109 px** (a mismatch inside HDC data).  Retrained with neighbour-level photos → **86.4%**.'],.4,5.7,12.5,1.3,15)
# ---------- L9
s=sl('Lesson 9: Zoom: measure the gap between text lines','Lesson 9','Zoom stretches line gaps; blur does not move line centres. Slide-and-compare finds the gap.')
pic(s,D/'f9_zoom.png',.3,1.2,8.8,3.9)
box(s,['**Problem:** zoom 1.5× makes the disk 1.5× bigger → level 9 looks like level 14–15. U-Net also sees wrong letter size.','**Key:** blur does not move text lines; zoom stretches the gap.','Normal HDC gap ≈ **279 px**. Gap ÷ 279 = zoom.','**Slide-and-compare:** first peak after 0 = one line gap.','**Heavy blur (L12–15):** fit HDC\'s 3-line layout template instead.','Then resize back and run the normal pipeline.'],9.3,1.2,3.7,5.9,13)
tx(s,'This sample: gap 254 px at 1.0×, 381 px at 1.5× → 381 / 254 = 1.50× (exact).',.4,5.3,8.7,.6,15,AC,True)
s=sl('Lesson 9: Zoom results','Lesson 9','Big wins at L7 and L9. Costs: L12 at normal size drops 89 → 81; L15 stays 38–57%.')
pic(s,B/'slides/c_zoom.png',.3,1.2,12.7,3.6,'OUTPUT')
tb(s,[['Test','Before','After'],['Level 9 at 1.5×','11%','89%'],['Level 7 at 0.5×','72%','98%'],['Level 12 at 1.5×','0%','62%'],['Level 12 at 1.0× (cost)','89%','81%'],['Level 15, any zoom','—','38 – 57%']],.6,5.0,[4.0,1.6,1.6],14,.36)
box(s,['**Why the costs:** at normal size the detector sometimes thinks a photo is slightly zoomed and resizes it; at L15 lines melt together so the zoom cannot be read reliably.'],8.3,5.0,4.7,2.1,14)
# ---------- L10
s=sl('Lesson 10: One general model for any document','Lesson 10','Input: blurred + two Wiener un-blurs + radius map from our blind estimate. Trained on synthetic book pages, random text and FUNSD training forms.')
box(s,['**Why:** HDC U-Nets only know HDC (one camera, 2 fonts, 3 lines).','**Training data (made on the computer):** Gutenberg book pages, random letter lines, real FUNSD training forms, blurred with random disks + noise.','**Blur relative to letter size:** radius ÷ font size from 0.03 to 0.6.','**4 inputs:** blurred · Wiener gentle · Wiener strong · radius map. Maths does the rough un-blur, the U-Net cleans up noise and fills the holes.','**Jitter:** trained with a deliberately wrong radius (0.65–1.6×) so estimate errors do not hurt.','U-Net base 32, 6 levels; version v3 with the real-scan prior.'],.4,1.3,5.6,5.8,14)
tx(s,'Each row: original  |  blurred (INPUT)  |  our output (OUTPUT). Rows: unseen book font r=8 · real scanned form r=6 · invoice r=6',6.2,1.05,6.8,.4,12,AC,True)
pic(s,B/'out_univ3/figs/unseen_fonts_0_r8.png',6.2,1.3,6.8,2.0)
pic(s,B/'out_v3eval/figs/funsd_test_0_r6.png',6.2,3.5,6.8,2.0)
pic(s,B/'out_v3eval/figs/invoices_0_r6.png',6.2,5.4,6.8,1.9)
s=sl('Lesson 10: Results on documents it never saw','Lesson 10','Character error rate: lower is better.')
pic(s,B/'slides/c_docs.png',.3,1.2,6.8,4.4,'OUTPUT')
tb(s,[['Test set','r','Error before','Error after'],['Unseen fonts / book','8','46%','4%'],['','16','88%','10%'],['FUNSD forms (test)','4','57%','23%'],['','6','79%','28%'],['','12','90%','43%'],['Invoices','4','41%','12%'],['','6','79%','33%']],7.3,1.3,[2.6,.6,1.3,1.3],14,.42)
box(s,['**On HDC, never trained on HDC** (photo shrunk 4×): L0–7 **97–100%**, L8 94%, L9 86%, L10–12 64–68%, L13 55%, L14–15 29%. The specialised HDC U-Nets stay best at high levels (97.1% avg).'],.4,5.8,12.5,1.3,15)
# ---------- summary
s=sl('All 10 lessons in one breath')
tx(s,['**1** Photo = numbers → **2** blur = averaging → **3** over a disk (defocus)',
'**4** the disk deletes certain stripe widths → **5** they show as dark rings in the frequency map',
'**6** the computer finds the ring size → radius (r̂ = 67 for a true 69.5)',
'**7** checked against HDC dot/line photos: within 4% at L6–19',
'**8** radius → level → background → U-Net: **97.1% fully blind** on 640 test photos',
'**9** zoom fixed by measuring the text-line gap (11% → 89% at L9, 1.5×)',
'**10** one general model for scans, forms and invoices'],.8,1.4,11.8,5.5,20)
p.save(B/'slides/Blind_Deblurring_Lessons.pptx'); print(len(p.slides._sldIdLst))
