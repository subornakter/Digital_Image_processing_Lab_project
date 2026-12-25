# SignalSight

### AI-Generated Image Detection Using Digital Image Processing, Machine Learning & Deep Learning

SignalSight is an AI-generated image analysis system that combines **Digital Image Processing (DIP), Machine Learning (ML), and Deep Learning (DL)** to analyze image characteristics and estimate whether an image is real or AI-generated.

Instead of relying only on visual appearance, SignalSight examines image signals such as frequency patterns, noise residuals, texture, edges, wavelets, and color distributions to identify statistical differences between real and AI-generated images.

The system also provides an interactive web application for image analysis, visual reports, benchmarking, and experimenting with digital image processing techniques.

---

## Table of Contents

- [Key Features](#key-features)
- [Technologies Used](#technologies-used)
- [Datasets](#datasets)
- [Methodology](#methodology)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Author](#author)

---

## Key Features

- **AI Image Detection:** Analyze uploaded images and estimate whether they are real or AI-generated.
- **Frequency Analysis:** Examine image patterns using FFT and DCT.
- **Noise Analysis:** Analyze noise residuals and statistical properties.
- **Texture Analysis:** Extract texture features using LBP and GLCM.
- **Wavelet Analysis:** Explore image details through Haar and DB2 wavelet decomposition.
- **Edge Detection:** Analyze image structures using Sobel, Laplacian, and Canny operators.
- **Color Analysis:** Examine RGB and HSV color distributions.
- **Machine Learning:** Train and evaluate classical ML classifiers.
- **Deep Learning:** Include a CNN-based baseline for comparative evaluation.
- **Interactive DIP Lab:** Experiment with image filtering, denoising, histogram equalization, FFT filters, and wavelet decomposition.
- **Performance Evaluation:** Generate accuracy, precision, recall, F1-score, confusion matrices, and ROC curves.
- **Robustness Testing:** Evaluate the effects of JPEG compression, resizing, blur, and noise.

---

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Image Processing | OpenCV, NumPy, SciPy, PyWavelets |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Data Visualization | Matplotlib |
| Web Application | Flask |
| Dataset Management | KaggleHub, Hugging Face |

---

## Datasets

SignalSight uses three datasets to investigate AI-generated image detection across different image types and resolutions.

| Dataset | Resolution | Purpose |
|---|---|---|
| CIFAKE | 32×32 | Low-resolution image detection |
| High-Resolution Faces | 256×256 | Real and AI-generated face analysis |
| BigGAN / GenImage | 128×128 | ImageNet-style real and generated image analysis |

---

## Methodology

```text
Input Image
    ↓
Preprocessing
    ↓
Feature Extraction (Frequency, Noise, Texture, Edge, Wavelet, Color)
    ↓
ML Classifiers  |  CNN Baseline
    ↓
Performance Evaluation
    ↓
Real / AI-Generated Estimate
```

1. **Image Preprocessing:** Prepare images for feature extraction.
2. **Feature Extraction:** Analyze frequency, noise, texture, edges, wavelets, and color.
3. **Model Training:** Train classical machine learning classifiers using the extracted features.
4. **Deep Learning Baseline:** Train a CNN model for comparative evaluation.
5. **Performance Evaluation:** Evaluate models using standard classification metrics.
6. **Image Prediction:** Generate a statistical estimate for uploaded images.

---

## Installation and Setup

### Prerequisites

- Python 3
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/subornakter/Digital_Image_processing_Lab_project.git
cd Digital_Image_processing_Lab_project
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

---

## Usage

1. Open the web application.
2. Upload an image.
3. Run the analysis.
4. Review the prediction and visual reports.
5. Use the DIP Lab to experiment with filters and transformations.

---

## Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC Curve

Robustness is tested under JPEG compression, resizing, blur, and noise.

---

## Limitations

- The prediction is a statistical estimate, not proof that an image is real or AI-generated.
- Performance may drop on images from generators that are not represented in the training data.
- Compression, resizing, blur, and noise can affect the results.

---

## Future Work

- Add images from newer generative models, including diffusion models.
- Improve cross-dataset generalization.
- Explore stronger deep learning architectures.
- Add explainability visualizations for predictions.

---

## Author

**GitHub:** [subornakter](https://github.com/subornakter)

---

## Acknowledgements

Thanks to the creators of the CIFAKE and GenImage datasets and to the open-source Python community.
