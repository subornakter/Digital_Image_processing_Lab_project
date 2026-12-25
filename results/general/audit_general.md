# General-Profile Shortcut Audit

- JPEG quality: `90`
- Audit status: **shortcut-affected**
- Warning threshold: accuracy > `65%`

## Generator distributions

- **DALLE3**: 600 images; formats={'jpeg': 600}; file size median=34365 bytes.
- **MS_COCO**: 3000 images; formats={'jpeg': 3000}; file size median=95232 bytes.
- **Midjourney**: 600 images; formats={'jpeg': 600}; file size median=45622 bytes.
- **SD21**: 600 images; formats={'jpeg': 600}; file size median=167868 bytes.
- **SD3**: 600 images; formats={'jpeg': 600}; file size median=247854 bytes.
- **SDXL**: 600 images; formats={'jpeg': 600}; file size median=218270 bytes.

## Source-metadata shortcut baseline

- LogisticRegression: accuracy=0.953, AUC=0.959
- RandomForestClassifier: accuracy=1.000, AUC=1.000

## Processed-image shortcut baseline

- LogisticRegression: accuracy=0.931, AUC=0.958
- RandomForestClassifier: accuracy=1.000, AUC=1.000

> **LOUD WARNING:** A shortcut baseline exceeded 65% accuracy. The general profile must not be marked reliable.
