
<p align="center">
  <img src="https://github.com/chandrabhuma/DQVision/blob/main/DQVision_banner.png"
       alt="DQVision - Dataset Quality Assessment for Computer Vision"
       width="100%">
</p>

<h1 align="center">DQVision</h1>

<p align="center">
  <b>Know Your Dataset Before You Train Your Model.</b>
</p>




[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Version](https://img.shields.io/badge/Version-0.1.0-brightgreen.svg)](https://github.com/chandrabhuma/DQVision/releases)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-CPU%20%7C%20GPU-lightgrey.svg)]()
[![GitHub](https://img.shields.io/badge/GitHub-DQVision-black?logo=github)](https://github.com/chandrabhuma/DQVision)

**DQVision** is an open-source Python toolbox designed to systematically assess the quality, diversity, integrity, redundancy, and statistical characteristics of image datasets used in computer vision research.

Before training a deep learning model, it is important to understand the dataset itself. Class imbalance, redundant images, corrupted files, limited diversity, and unusual image characteristics can influence model development and evaluation.

DQVision addresses these concerns through six integrated assessment modules and an automated analysis pipeline that generates detailed CSV reports, publication-quality visualizations, and a consolidated PDF report.

---

## ✨ Key Features

DQVision provides six complementary dataset assessment modules.

### 1. 📊 Dataset Statistics
Understand the structural characteristics of your dataset.

- Total number of images
- Number of classes
- Class-wise image distribution
- Class imbalance analysis
- Normalized class entropy
- Gini-based class distribution analysis
- Effective number of classes

### 2. 🖼️ Image Properties Assessment
Examine the technical characteristics of individual images.

- Image width and height
- Image resolution
- Aspect ratio
- File size
- Color mode
- Pixel intensity statistics
- Mean, standard deviation, minimum and maximum pixel values

### 3. 🎨 Pixel Diversity Analysis
Evaluate image intensity distributions and statistical diversity.

- Grayscale intensity histograms
- Histogram entropy
- Intra-class diversity
- Inter-class diversity
- Jensen–Shannon distance-based comparison
- Pairwise image diversity analysis

### 4. 🔁 Redundancy Analysis
Identify repeated and visually similar images.

- Exact duplicate detection
- Near-duplicate detection
- Perceptual hashing (pHash)
- Hamming distance-based similarity
- Class-wise redundancy statistics
- Cross-class duplicate candidate identification

### 5. 🛡️ Dataset Integrity Assessment
Evaluate the technical validity of image files.

- Corrupted image detection
- Zero-byte file detection
- Invalid image dimensions
- Unexpected image formats
- File extension mismatches
- Duplicate filename identification
- Class-wise integrity statistics

### 6. 📈 Statistical Outlier Detection
Identify images with unusual statistical characteristics.

- Interquartile Range (IQR) method
- Robust Z-score method
- Image-level outlier identification
- Metric-wise outlier analysis
- Class-wise outlier statistics

**Important:** Statistical outliers and near-duplicate candidates are indicators for further inspection, not automatic evidence of defective images.

---

## 🚀 Why DQVision?

Traditional computer vision workflows often proceed directly from dataset loading to model training. However, dataset characteristics can significantly influence the reliability and interpretation of experimental results.

DQVision introduces a systematic dataset assessment stage before model development.

| Capability | DQVision |
|---|---|
| Dataset statistics | ✓ |
| Class imbalance assessment | ✓ |
| Image property analysis | ✓ |
| Pixel-level diversity | ✓ |
| Exact duplicate detection | ✓ |
| Near-duplicate detection | ✓ |
| Dataset integrity assessment | ✓ |
| Statistical outlier detection | ✓ |
| Automated visualizations | ✓ |
| CSV report generation | ✓ |
| Consolidated PDF report | ✓ |
| Single-call assessment pipeline | ✓ |

### What makes DQVision useful?

- **Six integrated modules:** Multiple dataset quality dimensions in one toolbox.
- **Automated workflow:** Execute all assessments through a single Python function call.
- **No pretrained models required:** Conventional image-processing and statistical methods are used.
- **CPU-friendly:** No dedicated GPU is required.
- **Research-oriented outputs:** CSV files, visualizations, and consolidated PDF reporting.
- **Modular architecture:** Individual assessment modules can also be used independently.

---

## 📦 Installation

### Option 1: Install from GitHub

Clone the repository:

```bash
git clone https://github.com/chandrabhuma/DQVision.git
cd DQVision
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install DQVision:

```bash
pip install -e .
```

### Option 2: Google Colab Installation

DQVision can be used directly in Google Colab without configuring a local Python environment.

**Step 1: Clone the repository**

```python
!git clone https://github.com/chandrabhuma/DQVision.git
```

**Step 2: Install dependencies**

```python
%cd /content/DQVision
!pip install -r requirements.txt
```

**Step 3: Install DQVision**

```python
!pip install -e .
```

**Step 4: Import the package**

```python
from dqvision import DQVision

print("DQVision installed successfully!")
```

---

## 📁 Dataset Organization

DQVision expects the dataset to be organized into class-specific directories.

```text
dataset/
│
├── Class_1/
│   ├── image001.jpg
│   ├── image002.jpg
│   └── ...
│
├── Class_2/
│   ├── image001.jpg
│   ├── image002.jpg
│   └── ...
│
├── Class_3/
│   ├── image001.jpg
│   └── ...
│
└── Class_4/
    ├── image001.jpg
    └── ...
```

Each subdirectory represents a separate image class.

---

## ⚡ Quick Start

DQVision provides a simple interface for executing the complete dataset quality assessment pipeline.

```python
from dqvision import DQVision

# Initialize DQVision
analyzer = DQVision(
    dataset_path="/content/dataset",
    output_dir="/content/DQVision_Output",
    dpi=300
)

# Execute all assessments
results = analyzer.run()
```

That's it!

The pipeline automatically executes all six assessment modules and generates the corresponding reports and visualizations.

---

## 📂 Accessing Individual Results

The `run()` method returns a dictionary containing the assessment results.

```python
# Dataset statistics
print(results["dataset_stats"])

# Class distribution
print(results["class_distribution"])

# Image properties
print(results["image_properties"].head())

# Pixel-level metrics
print(results["pixel_metrics"].head())

# Intra-class diversity
print(results["intra_diversity"])

# Inter-class diversity
print(results["inter_diversity"])

# Redundancy assessment
print(results["redundancy_summary"])

# Dataset integrity
print(results["integrity_summary"])

# Statistical outliers
print(results["outlier_classwise"])
```

The returned dictionary also retains the analyzer objects, allowing access to the individual analysis modules.

---

## 📊 Automated Reports and Visualizations

DQVision automatically generates three types of outputs.

### 1. CSV Reports
Detailed numerical results for further analysis and statistical interpretation.

### 2. Visualizations
Graphical representations of dataset statistics, image properties, diversity, redundancy, integrity, and outlier characteristics.

### 3. Consolidated PDF Report
A comprehensive PDF report containing assessment summaries, tables, visualizations, and interpretation of dataset characteristics.

### Output Directory Structure

```text
DQVision_Output/
│
├── csv/
│   ├── dataset_stats.csv
│   ├── class_distribution.csv
│   ├── image_properties.csv
│   ├── pixel_metrics.csv
│   ├── intra_diversity.csv
│   ├── inter_diversity.csv
│   ├── redundancy_summary.csv
│   ├── redundancy_classwise.csv
│   ├── integrity_summary.csv
│   ├── integrity_classwise.csv
│   ├── outlier_classwise.csv
│   └── outlier_metricwise.csv
│
├── plots/
│   └── Assessment visualizations
│
└── reports/
    └── DQVision_Dataset_Quality_Report.pdf
```

---

## 🧪 Demonstration

DQVision has been tested on a Scanning Electron Microscopy (SEM) image dataset containing:

| Dataset characteristic | Value |
|---|---:|
| Total images | 8,116 |
| Number of classes | 4 |
| Image dimensions | 299 × 299 |
| Image categories | Fibres, Nanowires, Particles, Powder |

The complete automated pipeline was successfully executed, producing CSV assessment results, multiple visualizations, and a consolidated PDF report.

This demonstration illustrates the application of DQVision to scientific image datasets.

---

## ⚙️ Technical Requirements

- Python 3.9 or later
- NumPy
- Pandas
- Pillow
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- tqdm
- ImageHash
- ReportLab

DQVision does not require PyTorch, TensorFlow, pretrained vision models, or GPU acceleration.

---

## ⚠️ Important Considerations

- Pixel histogram diversity measures intensity-distribution differences; it does not directly measure semantic or morphological diversity.
- Near-duplicate detection identifies visually similar candidates that may require manual verification.
- Statistical outliers should be inspected before removal.
- Dataset integrity assessment does not guarantee label correctness.
- Dataset quality assessment alone cannot guarantee the absence of data leakage.

DQVision is intended as a dataset assessment and diagnostic toolbox, not an automatic dataset-cleaning or label-validation system.

---

## 📚 Citation

If you use DQVision in your research, please cite the software repository:

```bibtex
@software{bhuma_dqvision_2026,
  author       = {Bhuma, Chandramohan},
  title        = {DQVision: Dataset Quality Assessment for Computer Vision},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/chandrabhuma/DQVision}
}
```

For a permanent archival citation, a DOI can be added after depositing a release in Zenodo.

---

## 🙏 Acknowledgements

DQVision builds upon the Python scientific computing and open-source image-processing ecosystem.

We acknowledge the developers and maintainers of:

- [NumPy](https://numpy.org/) – Numerical computing.
- [Pandas](https://pandas.pydata.org/) – Data analysis and manipulation.
- [Pillow](https://python-pillow.org/) – Image processing.
- [SciPy](https://scipy.org/) – Scientific computing.
- [Scikit-learn](https://scikit-learn.org/) – Statistical and machine-learning utilities.
- [Matplotlib](https://matplotlib.org/) and [Seaborn](https://seaborn.pydata.org/) – Data visualization.
- [ImageHash](https://github.com/JohannesBuchner/imagehash) – Perceptual image hashing.
- [ReportLab](https://www.reportlab.com/) – PDF report generation.

We also acknowledge the broader open-source community for providing the tools and resources that support reproducible scientific computing.

---

## 🤝 Contributions

Contributions, suggestions, bug reports, and feature requests are welcome.

If you find DQVision useful or have ideas for improving the toolbox, please consider opening an issue or submitting a pull request.

---

## 📄 License

DQVision is released under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## 🔖 Version and Repository

**Current Version:** 0.1.0

**GitHub Repository:**  
https://github.com/chandrabhuma/DQVision

**Release:**  
https://github.com/chandrabhuma/DQVision/releases/tag/v0.1.0

---

### ⭐ If you find DQVision useful, please consider starring the repository and sharing it with the computer vision research community.

**DQVision — Know Your Dataset Before You Train Your Model.**
