# Blind deblurring (level unknown), PSF / kernel estimation, zoom, universal model

All HDC numbers: official 40 test photos per level. Level, PSF and scale are estimated from the photo only.

## Task 1: unknown level (0-15) -> estimate level -> deblur (blind v2, 640 photos)
| Setting | OCR acc | PSNR |
|---|---|---|
| True level given (oracle) | 94.7% | 23.00 |
| Level estimated, HDC calibration photo | 94.2% | 22.24 |
| Level estimated, one camera flat-field | 69.9% | 18.70 |
| Level estimated, NO calibration (vignetting model) | 85.6% | 19.46 |
Level: exact 68%, more than one level off for only a few photos (see slides). No-calibration OCR >= 97% for levels 0-9.

## Task 2: known kernel -> estimate (blind/task2_kernel_check)
Blind radius: exact on disks 5-240 px; 2-7% low on real HDC kernels, levels 3-15.
Pair-based estimate: relative kernel error 0.12-0.26.

## Task 3: blind PSF radius vs the real PSF (task3_psf_check/)
Reference: disk radius measured from HDC's photographed lines; the photographed dot gives the same value within ~6% (levels 5-19).
Blind estimate (median of 10 text photos per level) is within 4% of it at levels 6-19, 8% at level 5, 12-16% at levels 3-4.
Levels 0-2 (true radius 3-15 px) are underestimated by 18-43%, i.e. 1-6 px.
(An earlier version of this check was wrong: it measured a corner shadow instead of the dot.)

## Task 4: zoom 0.5-1.5x
Scale is recovered within ~3% up to level 9 and within ~13% at levels 12-15.
OCR (naive -> scale-aware): L9 s=1.5 10.9% -> 89.1%; L7 s=0.5 72.3% -> 97.7%; L12 s=1.5 ~0% -> 61.9%.

## Task 5: general document model v2, never trained on HDC, no calibration photo, photo shrunk 4x (40 test photos per level)
OCR by level 0-15: 100, 99.7, 99.2, 98.7, 99.4, 98.0, 96.1, 97.5, 92.5, 87.5, 62.8, 58.2, 64.7, 61.0, 31.2, 26.7 %
Without shrinking: 80% at level 5, 7% at level 9 (letters far larger than in training).

## Update: levels 10-15 retrained to need no calibration photo (k_nocal)
Test OCR, nothing given: L10 97.6, L11 97.1, L12 93.6, L13 91.4, L14 94.1, L15 86.4 %. Levels 0-15 average 97.1 %.
No test line (720) or photo occurs in the training data. Level 15 training photos have r ~119 px, test photos ~109 px.

## Update: general model v3 (trained with real FUNSD training forms; tested on unseen forms and invoices)
Blind radius on real scans now correct when the reference spectrum comes from FUNSD training scans (2.04 for 2, 5.98 for 6).
OCR error, blurred -> deblurred: forms r=4 57->23%, r=6 79->28%, r=12 90->43%; invoices r=4 41->12%, r=6 79->33%.
Unseen fonts/book: r=8 46->4%, r=16 88->10%. Same model on HDC (photo shrunk 4x, no HDC training): levels 0-9 86-100%.
Deck: slides/Blind_Deblurring_Thursday.pptx (12 slides), notes: slides/Speaking_Notes.md
