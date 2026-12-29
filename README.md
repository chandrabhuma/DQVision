
<p align="center">
  <img src="https://github.com/chandrabhuma/DQVision/blob/main/DQVision_banner.png"
       alt="DQVision - Dataset Quality Assessment for Computer Vision"
       width="100%">
</p>

<h1 align="center">DQVision</h1>

<p align="center">
  <b>Know Your Dataset Before You Train Your Model.</b>
</p>




<p align="center">
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg">
  </a>
  <a href="https://github.com/chandrabhuma/DQVision/releases">
    <img src="https://img.shields.io/badge/Version-0.1.0-brightgreen.svg">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg">
  </a>
  <a href="https://github.com/chandrabhuma/DQVision">
    <img src="https://img.shields.io/badge/CPU-Friendly-success.svg">
  </a>
  <a href="https://github.com/chandrabhuma/DQVision">
    <img src="https://img.shields.io/badge/GitHub-DQVision-black?logo=github">
  </a>
</p>

---
<p align="center">
  <img src="https://github.com/chandrabhuma/UQBench/blob/main/bec_logo.jpg"
       alt="College Logo"
       width="130">
</p>
<p align="center">
  <strong>Developed by</strong><br>
  <strong>Dr. B. Chandra Mohan</strong><br>
  Professor, Department of Electronics and Communication Engineering<br>
  Bapatla Engineering College, Bapatla-522102
</p>

## 🔬 About DQVision

**DQVision** is an open-source Python toolbox for systematic assessment of image datasets used in computer vision research.

It provides six complementary modules to examine dataset composition, image characteristics, pixel-level diversity, redundancy, file integrity, and statistical outliers. An integrated pipeline combines these assessments into a unified workflow, generating detailed CSV reports, visualizations, and a comprehensive PDF report.

### 🧩 Six Integrated Assessment Modules

| Module | Assessment Focus |
|:---|:---|
| 📊 **Dataset Statistics** | Class distribution, imbalance, entropy, and dataset composition |
| 🖼️ **Image Properties** | Dimensions, resolution, aspect ratio, file size, and pixel statistics |
| 🎨 **Pixel Diversity** | Intensity distributions, entropy, and intra-/inter-class diversity |
| 🔁 **Redundancy Analysis** | Exact duplicates, near-duplicates, and perceptual similarity |
| 🛡️ **Dataset Integrity** | Corrupted files, invalid dimensions, and format inconsistencies |
| 📈 **Outlier Detection** | Unusual image characteristics using IQR and Robust Z-score methods |

### ⚙️ Automated Assessment Pipeline

DQVision integrates all six modules into a single automated workflow.

| 📁 CSV Reports | 📊 Visualizations | 📑 PDF Report |
|:---:|:---:|:---:|
| Detailed numerical results | Graphical assessment summaries | Consolidated dataset quality report |

### ⭐ Key Highlights

- **Single-call execution:** Run all six assessments through one Python command.
- **Model-independent assessment:** No pretrained deep learning models required.
- **CPU-friendly:** No dedicated GPU required.
- **Modular architecture:** Assessment components can also be used independently.
- **Research-oriented outputs:** Structured numerical results and comprehensive reports.

**Assess first. Understand better. Train smarter.**





### ⚙️ Automated Assessment. Comprehensive Insights.

An integrated assessment pipeline transforms dataset analysis into actionable research outputs:

| 📁 CSV Reports | 📊 Visual Analytics | 📑 Consolidated PDF |
|:---:|:---:|:---:|
| Detailed numerical results | Publication-quality visualizations | Comprehensive assessment summary |

### 💡 Our Philosophy

**Assess first. Understand better. Train smarter.**

DQVision aims to make dataset quality assessment an accessible and reproducible step in computer vision research.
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
