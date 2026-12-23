# HDC2021 text recogniser (CRNN / Mamba)

Our own OCR for HDC2021 deblurring results: 3 lines of Times or Verdana text, characters A–Z a–z 0–9.
Trained on sharp photos, U-Net-deblurred photos and synthetic lines with smudge damage ("robust"), so it reads deblurred output well.

| Level 12 test (40 imgs), character error | sharp | U-Net | U-Net+diffusion |
|---|---|---|---|
| Tesseract | 20.6% | 39.1% | 33.1% |
| **crnn_robust.pt** | 0.2% | **5.5%** | **5.8%** |
| mamba_robust.pt | 0.0% | 5.8% | 6.3% |

Level 8 test (U-Net output): CRNN char_acc 0.992, token_acc 0.942 (EasyOCR 0.860 / 0.300).

## Install
    pip install torch numpy scipy pillow

## Use
    python read_text.py deblurred.png                       # CRNN, background estimated automatically
    python read_text.py deblurred.png --model mamba
    python read_text.py deblurred.png --background CAM01_PSF.tif   # best for HDC: the empty-paper (PSF) photo

In Python:

    import ocr_lib as O
    m = O.load('crnn_robust.pt', 'crnn')            # or ('mamba_robust.pt', 'mamba'); add 'cuda' as 3rd arg for GPU
    print(O.read_file(m, 'deblurred.png'))          # 'line1 line2 line3'
    print(O.read(m, ink))                           # ink = background - image (float, >= 0), if you have it

## How it works
image → ink map (background − image) → split into 3 lines → each line resized to 64 px high →
CNN (64×W → W/4 feature columns) → BiLSTM (crnn) or 4 bidirectional Mamba blocks (mamba) → CTC → text.

## Limits
Expects 3 lines of dark text on plain light paper, letters and digits only (no punctuation),
roughly straight lines. Not a general-purpose OCR.
