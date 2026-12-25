# SignalSight

**AI-generated image analysis with Digital Image Processing (DIP), ML and DL.**

[বাংলা পূর্ণাঙ্গ প্রজেক্ট গাইড](docs/PROJECT_GUIDE_BN.md)

SignalSight measures image signals—frequency, noise residuals, wavelets,
texture, edges and color—then reports a calibrated statistical estimate of
whether those signals resemble its labeled training examples. It does not
establish image authenticity. CIFAKE's active profile is the classical DIP
model; a compact CNN is available as a separate deep-learning baseline.

The web app includes a forensic-style signal report, patch-score visual aids,
a per-image DIP Lab, benchmark charts and a short theory guide. Uploads are
temporary. Optional reduced-thumbnail history is stored only in browser
localStorage and can be cleared there.

## Dataset design

The same feature pipeline is designed to compare two different resolutions:

| Dataset ID | Source | Reference size | Role |
|---|---|---:|---|
| `cifake` | Kaggle: `birdy654/cifake-real-and-ai-generated-synthetic-images` | 32×32 | Low-resolution baseline |
| `highres_faces` | Kaggle: `xhlulu/140k-real-and-fake-faces` | 256×256 | High-resolution experiment (about 140K face images) |
| `biggan` | Hugging Face: [`nebula/GenImage-arrow`](https://huggingface.co/datasets/nebula/GenImage-arrow) | 128×128 | ImageNet-style real/generated images; BigGAN profile |

KaggleHub downloads the complete Kaggle datasets to its cache; allow for
significant network transfer and disk use. BigGAN streams a reproducible,
balanced 5,000-per-class sample from the GenImage training split and saves it
under `data/biggan/`. The Hugging Face mirror documents the original GenImage
source, labels, and **CC BY-NC-SA 4.0** terms; use is non-commercial and must
follow the upstream [GenImage license](https://github.com/GenImage-Dataset/GenImage/blob/main/License).
`--full-dataset` uses every image available locally; the BigGAN downloader
stages 5,000 per class by default rather than mirroring the full 21.8 GB train
split. BigGAN's reported test metrics come from an internal stratified holdout
of this sampled training data, not from GenImage's official test split.

Each dataset has a registry entry in `config.py` with its source, reference
size, root subdirectory and class-folder patterns. Kaggle downloads are
referenced through `data/.dataset_paths/`; the BigGAN sample is stored locally
because it is converted from the streamed dataset format into image files.

### Kaggle credentials

Create a Kaggle API token in your Kaggle account. Either:

- Save `kaggle.json` at `%USERPROFILE%\.kaggle\kaggle.json`, or
- Set `KAGGLE_USERNAME` and `KAGGLE_KEY` in the current PowerShell session.

Keep the token private and do not commit it. Kaggle credentials are only
needed for `cifake` and `highres_faces`; the BigGAN sample is public on
Hugging Face and does not use KaggleHub.

## Setup (Windows PowerShell)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Python 3.10 or newer is supported.
The CIFAKE CNN runs on CPU and requires no CUDA-capable GPU.

## Commands

Download each dataset once:

```powershell
python main.py download --dataset cifake
python main.py download --dataset highres_faces
python main.py download --dataset biggan
```

Extract and cache DIP features (up to 5,000 images per class by default):

```powershell
python main.py extract --dataset cifake
python main.py extract --dataset highres_faces
```

Audit BigGAN's source metadata and test whether a small metadata-only classifier
can identify the class:

```powershell
python main.py audit --dataset biggan
```

The audit reports per-class format, width/height, JPEG quality estimate and
file-size distributions/statistics. Its shortcut baseline uses only format,
dimensions, file size and estimated JPEG quality; accuracy at or above 60%
triggers a prominent warning on balanced input; otherwise it must also exceed
the majority-class baseline by 10 percentage points. JPEG quality is an
estimate from quantization tables, not guaranteed encoder metadata. The JSON
report is saved to `results/biggan/bias_audit.json`.

Tune classical models, save the selected model, and evaluate its held-out split:

```powershell
python main.py train --dataset highres_faces
python main.py train --dataset biggan
```

For BigGAN and high-resolution faces, images can be round-tripped through the
same JPEG quality in both classes before cropping and feature extraction:

```powershell
python main.py extract --dataset biggan --reencode-jpeg-quality 90
python main.py train --dataset biggan --reencode-jpeg-quality 90
python main.py train --dataset highres_faces --reencode-jpeg-quality 90
```

The option changes the feature-cache key, so features are recomputed for the
selected quality. A `train` run with this option trains/evaluates both the
original and re-encoded inputs on the same deterministic records and split,
activates the re-encoded model, and writes before/after metrics to
`results/comparison/reencode_jpeg_comparison.md`. Re-encoding standardizes
format and JPEG quality; it does not normalize source dimensions.

For CIFAKE, use `train --dataset cifake` to train the active classical DIP
profile. The `train-deep` command below saves a separate CNN baseline and
cannot replace the active model metadata or metrics.

Train the CIFAKE deep-learning baseline (5,000 images per class by default;
evaluation uses all images in the official test folders):

```powershell
python main.py train-deep --dataset cifake
```

Increase training data or epoch count when time and memory allow:

```powershell
python main.py train-deep --dataset cifake --full-dataset --epochs 12
```

The CIFAKE CNN uses validation-selected thresholds and saves a separately
labelled baseline under `models/cifake/deep_learning_*` and
`results/cifake/deep_learning_metrics.json`. The active DIP model remains in
`models/cifake/metadata.json`. CIFAKE inference uses the whole image and area
interpolation to downscale images larger than 32×32 to 32×32, never upscaling.
This matches the CIFAKE training images, which are already downscaled to 32×32.
The profile is still intended for small CIFAR-style objects, not arbitrary
high-resolution scenes.

Use the full downloaded data when you have the required time and storage:

```powershell
python main.py train --dataset highres_faces --full-dataset
```

Run both datasets, all four experiment types, plots and the comparison report:

```powershell
python main.py experiments
```

The smaller default sample can also be set explicitly. Local datasets can be
used by passing a root path; for the two-dataset run, repeat the root option:

```powershell
python main.py experiments --subset-per-class 500
python main.py experiments --subset-per-class 500 `
  --dataset-root "cifake=D:\datasets\cifake" `
  --dataset-root "highres_faces=D:\datasets\faces"
```

`--dataset-root` is the directory above the configured `root_subdir`. Image
files must follow the class directory structure in `config.py`.

Read saved metrics and create the per-dataset confusion-matrix and ROC plots:

```powershell
python main.py evaluate --dataset highres_faces
```

Predict one image using an already-trained dataset model:

```powershell
python main.py predict --dataset highres_faces --image "D:\images\sample.png"
python main.py predict --dataset highres_faces --sensitivity balanced --image "D:\images\sample.png"
```

The default sensitivity is `balanced`; it uses the validation F2 cutoff.
`high_recall` remains available and can reduce missed generated images at the
cost of more false positives on real images. The UI can switch operating
points for an existing result without uploading the image again. The selected
cutoff has a configurable `±0.10` inconclusive band
(`INCONCLUSIVE_MARGIN` in `config.py`). Displayed benchmark accuracy includes
its protocol label: CIFAKE's official test split or an internal holdout from
training records, depending on the active model. The CIFAKE profile is trained
on small CIFAR-style objects, the high-resolution profile on face photos, and
BigGAN on 128×128 ImageNet-style objects and BigGAN generations.

Run an external evaluation using your own labeled images:

```powershell
python main.py external-test --dir external_test/
```

The folder must contain `real/` and `ai/` subfolders. The command evaluates
each registered saved profile using its balanced cutoff, reports accuracy,
AI recall and a confusion matrix, and writes per-profile failure thumbnails
plus a JSON report under `results/external_test/`. Results are labelled
"small external set, user-supplied; intended for unseen generators (not
independently verified)"; dataset size and generator provenance are not
verified by the command.

Generate JPEG/blur/resize/noise robustness curves, FFT frequency-band
ablations and a held-out failure-case gallery:

```powershell
python main.py diagnostics --dataset cifake
python main.py diagnostics --dataset highres_faces
python main.py diagnostics --dataset biggan
```

The CIFAKE and face diagnostics use their official test folders. GenImage
BigGAN has no local official test images in this project, so diagnostics use
the stratified internal holdout of its sampled training folder. The
interactive DIP Lab supports spatial filters, Non-local Means noise reduction,
edge operators, histogram equalization, FFT low/high/band-pass filters, wavelet
decomposition and noise residuals. Its adjustable denoising strength trades
noise removal against fine-detail preservation.

Run the web application at `http://127.0.0.1:8000`:

```powershell
python main.py serve
```

Use `python main.py --help` or `python main.py <command> --help` to see options.
For slow or memory-heavy full-data runs, reduce feature workers with `--jobs 1`
and keep grid-search workers conservative with `--search-jobs 1`.

## Experiment outputs

- `features/<dataset_id>/` — cached feature tables keyed by image source and
  crop size.
- `models/<dataset_id>/` — selected model and feature-schema metadata.
- `results/<dataset_id>/` — metrics, model comparisons, source distributions,
  feature importance, robustness/frequency diagnostics, benchmark failure
  thumbnails, bias audits and evaluation figures.
- `results/comparison/` — ablation, resolution, cross-dataset and spectral
  tables/plots, JPEG re-encoding comparisons, plus `summary.md`.

The generated report includes measured test metrics and short interpretations.
It contains placeholders until an experiment has actually been run; no
performance number is pre-filled.

## Method overview

- **Frequency:** 2D FFT, shifted log spectrum, radial power, high-frequency
  energy, peak structure and block-DCT statistics.
- **Noise:** source-minus-denoised residual statistics and residual spectrum.
- **Wavelets:** multi-level 2D Haar/db2 subband statistics.
- **Texture:** uniform Local Binary Patterns and multi-offset GLCM statistics.
- **Edges:** Sobel and Laplacian responses, Canny density and gradient
  orientation.
- **Color:** RGB/HSV histograms, entropy and inter-channel relationships.
- **Classifier:** stratified train/validation/test partitions, scaling inside
  scikit-learn pipelines, validation-based model selection and held-out
  evaluation. Random Forest feature importance is saved when available.

Images are never enlarged. CIFAKE inference uses whole-image area downscaling;
other profiles use a center crop. Training features use the registered dataset
preprocessing. Images smaller than the required model input are rejected.
Source dimensions and formats are recorded per class; JPEG re-encoding is
available through the preprocessing module when a controlled format comparison
is needed.

Scores describe these datasets and splits, not universal image authenticity.
Compression, resampling, source imbalance and unseen generators can change the
measured signals; read cross-dataset performance alongside held-out results.

## Limitations

- **Unseen generators:** benchmark metrics describe the listed datasets. A
  generator absent from training may produce different signals and score
  behavior.
- **Compression and resolution:** JPEG encoding, resizing, screenshots and
  repeated edits can alter frequency, noise and texture measurements. Quality
  estimates and reliability warnings are approximate, not forensic proof.
- **Dataset bias:** the BigGAN audit found a strong metadata-only shortcut.
  JPEG re-encoding does not remove all source differences, including original
  dimensions.
- **Domain shift:** CIFAKE is a 32×32 CIFAR-style object profile,
  `highres_faces` is face-focused, and BigGAN is ImageNet-like. Applying a
  mismatched profile can lower reliability.
- **Evaluation protocols:** CIFAKE official-test results and internal
  train-record holdouts are different protocols and must not be presented as
  directly comparable. Every accuracy shown in the app carries its protocol
  label, and mixed-protocol comparisons are explicitly warned.
- **Intended use:** SignalSight is a research and educational tool. Its
  probability, verdict, heatmaps, FFT, residuals and other visual aids are
  statistical outputs, not proof of authenticity or explanations of image
  origin.

### CIFAKE CNN benchmark

The previously recorded CPU CNN baseline used a 5,000-per-class CIFAKE training sample; 8,500 images
were used for gradient updates and 1,500 for validation, then the model was
evaluated on the untouched 20,000-image official test split. At the default
high-recall operating point (99%-validation-recall cutoff 0.0513), official
test-split accuracy was **85.70%**, AI-image precision
**78.41%**, AI-image recall **98.53%**, and ROC-AUC **97.52%**. It missed 147 of
10,000 generated test images and flagged 2,713 of 10,000 real images. The
F2-balanced cutoff (0.1066) produced **89.53%** accuracy, **84.37%** precision
and **97.04%** fake recall (296 fake misses and 1,798 real false alarms). The
default favors fewer missed generated images, with a measurable false-positive
cost. The balanced operating point remains the product default. Both results
apply only to CIFAKE's 32×32 CIFAR-style images.

### High-resolution face experiment

The current logistic-regression model uses 8,500 training images and a
1,500-image stratified holdout from the supplied training records; these are
not official test-set results. At the recall-focused cutoff, holdout accuracy
was **69.27%**, fake precision **62.24%**, fake recall **98.00%**, and ROC-AUC
**91.31%**. The F2-balanced cutoff achieved **80.33%** accuracy, **73.48%**
precision, and **94.93%** fake recall. The high-recall setting has a substantial
false-positive cost, so use the balanced setting where that tradeoff is
unacceptable.

### BigGAN evaluation limit

The project downloads only GenImage's BigGAN training sample; it does not have
the official BigGAN test images locally. Therefore the active BigGAN model's
saved score is an internal held-out result, and external generalization must be
measured with `diagnostics` or a separately supplied test set. Older benchmark
numbers from different saved weights are not claimed as results for the active
model. The current gradient-boosting model used 8,436 training records and a
1,489-image stratified holdout from the 9,925 discovered samples. On that
internal holdout, the recall-focused operating point achieved **98.25%**
accuracy, **97.88%** fake precision, **98.67%** fake recall and **99.90%**
ROC-AUC. The F2-balanced point achieved **98.05%** accuracy and **99.07%** fake
recall. These scores are not an independent GenImage test-set result.
The metadata-only audit on the current BigGAN sample achieved **98.76%**
held-out accuracy using only source format, original dimensions, file size and
estimated JPEG quality. Both classes use PNG, but the sampled real images have
varied dimensions while all generated images are 128×128. This is a severe
source shortcut; JPEG re-encoding does not remove the dimension difference, so
the benchmark still needs careful interpretation.

## Tests

```powershell
python -m pytest -q
```

## Project layout

```text
README.md
docs/
  PROJECT_GUIDE_BN.md
config.py
main.py
requirements.txt
data/
features/
models/
notebooks/
  01_exploration.ipynb
results/
  comparison/
src/
  audit.py
  dataset.py
  diagnostics.py
  dip_lab.py
  download_data.py
  evaluate.py
  experiments.py
  models.py
  predict.py
  preprocessing.py
  reporting.py
  visualize.py
  features/
    color.py
    edge.py
    extractor.py
    frequency.py
    noise.py
    texture.py
    wavelet.py
webapp/
  server.py
  static/
    assets/
    css/style.css
    js/app.js
  templates/
    about.html
    analysis.html
    base.html
    detector.html
    dip_lab.html
    index.html
    theory.html
tests/
```
