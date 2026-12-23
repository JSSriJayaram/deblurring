# Review prep checklist (one item at a time; tick it only when you can explain it in your own words)

## Part A: The problem
- [ ] 1. What the HDC2021 challenge is and why deblurring matters (motivation)
- [ ] 2. What blur is, as maths: y = k * x + noise (convolution, PSF, radial distortion)
- [ ] 3. Why simple inversion fails: ill-posed problems and noise blow-up (our Wiener experiment)
- [ ] 4. Blind deblurring as a hard problem: P, NP, NP-hard and NP-complete (the circles), what is and isn't proven, and which part we solved

## Part B: Measuring success
- [ ] 5. PSNR: what it is, the formula, what "dB" means
- [ ] 6. SSIM: what it measures that PSNR misses
- [ ] 7. OCR metrics: character accuracy (Levenshtein), token accuracy, letters correct; why OCR is the real judge

## Part C: Our methods
- [ ] 8. Forward model: learning the 701×701 kernel and the lens distortion
- [ ] 9. CNNs, then the U-Net (encoder, decoder, skip connections), then our pipeline
- [ ] 10. Training tricks: synthetic text pretraining, then real fine-tuning
- [ ] 11. Diffusion: noise, then denoise; why we use it as a residual refiner on top of the U-Net
- [ ] 12. CRNN OCR: CNN, then BiLSTM, then CTC loss
- [ ] 13. Mamba OCR: state-space models and how they differ from LSTMs and Transformers

## Part D: Levels 15–19 (the hard frontier)
- [ ] 14. What breaks at levels 15–19: information loss, at the noise floor
- [ ] 15. Curriculum learning: start from an easier level's model, then step up
- [ ] 16. Level 17 experiments: forward-model fits, noise check, glyph oracle, photo-swap, and what each proved
- [ ] 17. The "dynamic programming" idea: whole-line decoding / re-ranking with a language-style search; why it could beat letter-by-letter decoding (future work)

## Part E: Results and story
- [ ] 18. Results table: which levels pass (0–16), where and why it fails
- [ ] 19. All experiments: one line each on why we did it and what we learned
- [ ] 20. Future scope, plus likely reviewer questions and answers
