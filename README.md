# SignalSight

### AI-Generated Image Detection Using Digital Image Processing, Machine Learning & Deep Learning

SignalSight is an AI-generated image analysis system that combines **Digital Image Processing (DIP), Machine Learning (ML), and Deep Learning (DL)** to analyze image characteristics and estimate whether an image is real or AI-generated.

Instead of relying only on visual appearance, SignalSight examines image signals such as frequency patterns, noise residuals, texture, edges, wavelets, and color distributions to identify statistical differences between real and AI-generated images.

The system also provides an interactive web application for image analysis, visual reports, benchmarking, and experimenting with digital image processing techniques.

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

## Datasets

SignalSight uses three datasets to investigate AI-generated image detection across different image types and resolutions.

| Dataset | Resolution | Purpose |
|---|---|---|
| CIFAKE | 32×32 | Low-resolution image detection |
| High-Resolution Faces | 256×256 | Real and AI-generated face analysis |
| BigGAN / GenImage | 128×128 | ImageNet-style real and generated image analysis |

## Methodology

The project follows a signal-based image analysis approach.

1. **Image Preprocessing:** Prepare images for feature extraction.
2. **Feature Extraction:** Analyze frequency, noise, texture, edges, wavelets, and color.
3. **Model Training:** Train classical machine learning classifiers using extracted features.
4. **Deep Learning Baseline:** Train a CNN model for comparative evaluation.
5. **Performance Evaluation:** Evaluate models using standard classification metrics.
6. **Image Prediction:** Generate a statistical estimate for uploaded images.

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/subornakter/Digital_Image_processing_Lab_project.git
cd Digital_Image_processing_Lab_project
### 2. Create a Virtual Environment

```bash
python -m venv .venv

### 3. Activate the Environment

**Windows:**

```bash
.venv\Scripts\activate

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt

### 5. Download a Dataset

For example, to download the CIFAKE dataset:

```bash
python main.py download --dataset cifake
python main.py download --dataset highres_faces
python main.py download --dataset biggan
### 6. Run the Web Application

```bash
python main.py serve

## **Project Structure**

```plaintext
SignalSight/
│
├── config.py
├── main.py
├── requirements.txt
├── README.md
│
├── data/
├── features/
├── models/
├── results/
│
├── notebooks/
│   └── 01_exploration.ipynb
│
├── src/
│   ├── features/
│   │   ├── color.py
│   │   ├── edge.py
│   │   ├── extractor.py
│   │   ├── frequency.py
│   │   ├── noise.py
│   │   ├── texture.py
│   │   └── wavelet.py
│   │
│   ├── preprocessing.py
│   ├── models.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── diagnostics.py
│   ├── experiments.py
│   └── reporting.py
│
├── webapp/
│   ├── server.py
│   ├── static/
│   └── templates/
│
├── tests/
│
└── docs/
    └── PROJECT_GUIDE_BN.md


## Limitations

- Detection performance may vary for unseen AI image generators.
- Image compression, resizing, and editing can affect detection results.
- Dataset bias and source differences may influence classification performance.
- Different datasets represent different image domains and evaluation protocols.
- Predictions are statistical estimates, not definitive proof of image authenticity.

---

## Project Purpose

The primary goal of **SignalSight** is to explore how traditional Digital Image Processing techniques, combined with Machine Learning and Deep Learning, can contribute to AI-generated image analysis and detection.

This project focuses on understanding image signals and evaluating their usefulness in distinguishing real images from AI-generated images.

---

## Project Information

- **Developed by:** Suborna Akter
- **Project Type:** Digital Image Processing & AI Research Project
- **GitHub:** [Suborna Akter](https://github.com/subornakter)
    
