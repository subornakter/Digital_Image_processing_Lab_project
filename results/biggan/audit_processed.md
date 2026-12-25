# BigGAN Processed-Image Shortcut Audit

- Real-image mode: `downscale`
- JPEG quality: `90`
- Readable processed images: `9925`
- Train/test split: `75%` / `25%` (seed `42`)

Real images are resized whole-image to 128x128 with INTER_AREA and fake geometry is left unchanged; both classes are then round-tripped through the same in-memory JPEG quality.
Original dimensions are retained only as explicit size/aspect features.

| Classifier | Accuracy | ROC-AUC |
|---|---:|---:|
| LogisticRegression | 0.998 | 1.000 |
| RandomForestClassifier | 1.000 | 1.000 |

Features: re-encoded JPEG byte size, grayscale mean and standard deviation, grayscale Laplacian variance, and original width, height, aspect ratio, and pixel count. No filenames or paths are used.

This is a shortcut baseline, not the image detector's performance.

> **WARNING:** At least one shortcut classifier exceeds 65% accuracy. The processed dataset still contains strong class-correlated non-semantic signals.
