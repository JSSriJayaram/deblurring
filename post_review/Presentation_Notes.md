# Work since the last review: speaking notes

Deck: `post_review/Post_Review_Work.pptx` (11 slides). All numbers are on the **official 40 test images per level**, which were never used for training or for choosing settings.

---

## 1. Intermediate outputs for all 20 levels
- **What:** For every level we saved each stage of the pipeline:
  - blurred input
  - background (PSF photo) removed
  - undistorted image
  - encoder 1–4 activations, bottleneck, decoder
  - U-Net output
  - diffusion residual
- **Where:** `HDC_UNet_Diffusion_Internals_All_Levels.docx`, which also includes the per-level distortion table.
- **Key points to say:**
  - Distortion (a, b) and kernel sum are fitted **independently per level**, yet they follow a smooth trend. Kernel sum goes from 0.996 at L0 to 0.27 at L19, so the forward-model fit is physically consistent.
  - **Why the images look "white":** after subtracting the PSF photo, paper ≈ 0 and ink is negative. Display stretching makes the paper look white.
  - The same subtraction is done for train **and** test, each with its own calibration photo.

## 2. Power-of-2 input (supervisor's suggestion)
- **What we tested:** U-Net input resized to 1024×2048 instead of 1460×2360. We also tried padding to 1472×2368, which divides cleanly into the U-Net's 5 halvings.
- **Same everything else:** forward model, training budget, seed.

| Level | Current | Power of 2 | Padding |
|---|---|---|---|
| 5 | **24.20 dB / 19.5%** | 23.52 / 19.6% | 22.85 / 19.6% |
| 9 | **21.34 / 29.6%** | 20.55 / 31.9% | 20.16 / 32.2% |
| 13 | **20.80 / 43.1%** | 19.93 / 46.7% | — |

*(PSNR / Tesseract character error)*

- **Is the drop real?** A seed check at L5 gave 24.20 / 24.36 / 24.22 dB, a spread of only 0.16 dB, so the 0.7–0.9 dB drop is real.
- **Why it's worse:** resizing shrinks thin strokes, especially Times serifs, and the upsampling back blurs them.
- **Decision:** keep native resolution.

## 3. Level 15 decoding (smarter reading of the OCR output)
- **Pipeline:**
  - The CRNN gives per-column character probabilities.
  - **CTC prefix beam search** (width 32) keeps the top candidate strings per line, not just the single greedy one.
  - **Exact CTC probability** of each candidate is computed with both our CRNN and Mamba OCR.
  - **Physics score:** render the candidate text in the right font and size, blur it with our fitted kernel, and compare with the actual blurred photo.
  - The weight between the two scores was tuned on validation only.
- **Test results:**

| Method | Accuracy |
|---|---|
| Greedy CRNN | 56.6% |
| On diffusion output | 59.1% |
| Physics re-rank | 59.9% |
| **OCR re-rank** | **63.6%** (Verdana **72.6%**, passes) |

- **Problem found:** the correct line was among the candidates only 8% of the time on test, vs 82% on validation. That led to item 4.

## 4. Level 15 validation-vs-test gap
- **Symptom:** validation 90% vs test 63%. In PSNR, the gap is 3.4 dB at L15 vs about 1 dB at L14 and L16 (bar chart).
- **What we ruled out:**
  - **Text size/position:** the same within 2 px.
  - **Sharp calibration photos:** identical.
  - **Leakage:** none; validation = held-out training photos.
- **What we found:**
  - The test blurred photos have about 20% more spread/contrast.
  - The test blurred PSF photo is darker (mean 0.908 vs 0.930).
  - So the L15 test set was **captured in a different session**.
- **Tried:** rescaling the test input by α (0.7–1.05). No gain (chart), so it's not a simple brightness gain.
- **Conclusion:** adapt the recogniser instead (item 6).

## 5. Recognition-aware loss for the U-Net
- **Idea:** loss = L1 + 0.1·MSE + **β·CTC(frozen CRNN(U-Net output), true text)**, so the U-Net learns to produce *readable* strokes, not just correct pixels. The model is picked by validation OCR accuracy.
- **Runs:** β = 0.01 and β = 0.05, plus a **control with β = 0** (same extra training, no CTC term).

| Run | Test CRNN accuracy |
|---|---|
| Control | 60.7% |
| β = 0.01 | 60.7% |
| β = 0.05 | 60.0% |

- **Honest result:** no gain over the control. The CTC loss trained well (0.49 → 0.01 on training photos), but it doesn't transfer to the differently captured test photos.
- **If asked "then why did you do it?":** it was the natural recognition-aware idea. The control proves where the gain really came from: extra fine-tuning plus OCR-based model selection. This is a proper ablation.

## 6. OCR fine-tuned on restored levels 15–19 (biggest win)
- **Why:** our CRNN was trained on level-12-style output, so it had never seen L15–19 restoration artefacts.
- **How:**
  - Restore all training photos of each level with that level's U-Net.
  - Cut them into lines with the true text: 2,670 lines, plus 534 sharp lines so it doesn't forget clean text.
  - Augment with width, gamma and noise jitter.
  - Train 30 epochs and pick the best epoch on restored validation photos.

| Level | Before | After |
|---|---|---|
| 15 | 59.9% | **67.4%** (Verdana 72.9%) |
| 16 | 79.3% | **80.8%** |
| 17 | 55.2% | **70.3% → passes** |
| 18 | 31.8% | **49.5%** |
| 19 | 13.2% | **28.9%** |

## 7a. Length-constrained decoding on real HDC text
- **HDC texts are random characters.** Character entropy is 5.79 bits vs a maximum of 5.83, so word-level NLP can't help.
- **But the format is fixed:** 94% of lines are 10 characters.
- **Decoder:** an exact Viterbi search for the best string with exactly n characters, weighted by the length distribution of the training texts. It was verified against brute force on 600 random cases.
- **Gain:**
  - +0.3 to +0.7 points with the fine-tuned OCR (L15–17)
  - +1.3 to +2.7 points with the original OCR
  - The fine-tuned OCR already gets most lengths right.

## 7b. Meaningful text with a language model (NLP idea)
- **Pipeline:**
  - Take English lines from Project Gutenberg books.
  - Render them in the HDC layout (Times/Verdana, same size and positions).
  - **Blur with each level's fitted forward model plus noise.**
  - **Deblur with the U-Net** and read with the fine-tuned OCR.
  - Decode with CTC beam search **plus a 6-gram character language model**.
- **No cheating:**
  - The LM is trained on other books.
  - The LM weight is tuned on a separate validation book.
  - Test sentences come from *Emma*, which the LM never saw.

| Level | English, OCR alone | **English + LM** | Random, OCR alone | Random + LM |
|---|---|---|---|---|
| 15 | 87.5% | **93.2%** | 87.6% | 85.4% |
| 16 | 83.7% | **91.2%** | 86.3% | 84.4% |
| 17 | 62.9% | **69.7%** | 73.6% | 71.8% |
| 18 | 66.2% | **73.7%** | 75.0% | 72.5% |
| 19 | 56.6% | **65.4%** | 69.3% | 65.6% |

- **Message:**
  - The LM adds **+6 to +9 points** when the text has meaning.
  - On random text it slightly hurts. That's the control proving the gain comes from language structure.
  - So on real documents our system would do noticeably better than on the HDC benchmark.
- **Examples (level 17):**
  - "man And is he to be rewarded": OCR read "mqpAndis hetebe rewarded", and the LM version is closer.
  - "herself to feel so much pain": the LM fixed "mUchpain" → "muchpain".

## Summary slide: what to say
- **Worked:**
  - adapting the OCR to restored images (biggest gain)
  - re-ranking OCR candidates
  - a language model when text is meaningful
- **Didn't work, and we proved it with controls:**
  - power-of-2 resizing
  - padding
  - input rescaling
  - CTC loss on the U-Net
- **Next:**
  - plug the fine-tuned OCR into the level-15 re-ranking decoder
  - joint U-Net + OCR fine-tuning for levels 17–19
  - write the negative results up as ablation studies in the paper

## Likely questions
- **"Why does validation beat test so much at level 15?"**
  - The test photos came from a different capture session: different contrast and a different calibration photo.
  - We checked size, layout and leakage, and ruled them out.
- **"Is 70.3% at level 17 reliable?"**
  - It's on the 40 official test images, and the model was picked on validation only.
  - Typical seed noise is around 0.2 dB / 1–2 points.
- **"Why not a big LLM instead of the 6-gram model?"**
  - Lines are only about 10 characters, so a character n-gram captures most of the structure, runs inside the beam search, and needs no GPU.
  - A word-level transformer could re-rank the final candidates as future work.
- **"Did the LM ever see the test text?"**
  - No. The LM was trained on other books, tuned on a validation book, and tested on *Emma*.

---

## New slides: intermediate outputs (slides 12–29)

**Meaningful-text OCR readings (slide 12):** truth vs fine-tuned OCR alone vs OCR + language model, two sentences per level (15–19).

**For levels 15, 17 and 19, the meaningful-text slides show:**
- **Pipeline (8 panels):**
  1. sharp rendered text
  2. the fitted blur kernel
  3. after convolution
  4. after radial distortion + noise (the blurred input)
  5. undistorted image (U-Net input)
  6. U-Net output
  7. error map with PSNR
  8. ink map given to the OCR
- **OCR stage:**
  - each line is cropped and resized to 64 px high
  - a heat map shows the CRNN's per-column character probabilities; "_" is the CTC blank, and the bright cells are the characters it reads
  - original vs fine-tuned CRNN, with greedy and language-model readings
- **U-Net activations:** the 4 most active channels of every encoder, bottleneck and decoder stage.

**For an official Verdana test photo at levels 15, 17 and 19:**
- **Pipeline:**
  1. the blurred photo
  2. the calibration photo
  3. the photo minus the calibration photo
  4. undistorted image
  5. U-Net output
  6. final image
  7. ground-truth sharp photo
  8. error map
- **OCR stage:** original vs fine-tuned CRNN. At level 17:
  - truth `ShHAKtSw9R / 3qyQYEnfEW / Kz8kbnpHKu`
  - original `ShHAXSvz8B / 3qvQYtfElW / KzUkbnpHiKu`
  - fine-tuned `ShHAKtSwBR / 3qyQYEfEW / KzBkbnpHKu` (almost perfect)
- **U-Net activations.**

**What to say about the heat maps:**
- Each column is 4 pixel columns of the line.
- The OCR emits a character where a bright cell appears off the blank row.
- After fine-tuning, the spikes are sharper and land on the right characters.
- The language model then fixes the remaining near-misses when the text is real English.

---

## Test-time CV methods (levels 15–19): an ablation with no gain
Each method is applied to the existing U-Net and read with the fine-tuned OCR on the 40 official test images. Settings were chosen on validation photos only.

| Level | Base | Flip ensemble | Data-consistency refinement | Test-time training, reblur only (K=50) | Test-time training + anchor to original output (μ=0.5) |
|---|---|---|---|---|---|
| 15 | 67.4% / 18.04 | 14.1% / 17.11 | 68.1% / 18.00 | 67.5% / 17.06 | 66.6–67.3% / 18.04 |
| 16 | 80.8% / 19.50 | 16.2% | 80.9% / 19.50 | 72.0% / 17.89 | 80.4–80.7% |
| 17 | 70.3% / 18.07 | 13.6% | 70.4% / 18.07 | 56.5% / 17.19 | 70.4–70.6% |
| 18 | 49.5% / 16.95 | 10.4% | 49.3% / 16.96 | 29.7% / 16.26 | 49.2–49.4% |
| 19 | 28.9% / 15.96 | 11.3% | 29.1% / 15.97 | 19.0% / 15.49 | 28.6–29.3% |

*(Cells are OCR accuracy / PSNR in dB. "Reblur only" means no anchor term.)*

- **Methods and sources:**
  - flip self-ensemble
  - image-space data consistency with our fitted forward model (plug-and-play style)
  - per-image test-time training on the self-supervised reblur loss, as in "Clean Images are Hard to Reblur" and DIP-style test-time adaptation
- **Flips are destroyed:** the U-Net learned a text-orientation prior, so it is not flip-equivariant.
- **Reblur-only test-time training gets worse with more steps:** at 701-pixel blur many sharp images reblur to the same photo, so matching the blur alone drifts away from readable text.
- **Anchored test-time training and data-consistency refinement change ≤ 0.7 points:** the U-Net output already almost fits the forward model, so the remaining error is in the null space of the blur, which the physics alone can't recover.
- **Conclusion:** the gains have to come from better priors (recogniser and language), not from more physics at test time. This matches what worked earlier.
