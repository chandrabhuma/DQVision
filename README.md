
# DQVision
### Dataset Quality Assessment for Computer Vision

DQVision is a lightweight Python toolkit for assessing the quality, diversity, integrity, redundancy, and statistical characteristics of image datasets used in computer vision research.

It provides an automated pipeline that analyzes an image dataset and generates CSV reports, visualizations, and a consolidated PDF report.

## Features

DQVision V1 provides six assessment modules:

1. **Dataset Statistics**
   - Total number of images
   - Number of classes
   - Class distribution
   - Dataset imbalance statistics

2. **Image Properties**
   - Image dimensions and resolution
   - Aspect ratio
   - File size
   - Color mode
   - Pixel statistics

3. **Pixel Diversity**
   - Grayscale intensity distributions
   - Histogram entropy
   - Intra-class diversity
   - Inter-class diversity using Jensen-Shannon distance

4. **Redundancy Analysis**
   - Exact duplicate detection
   - Near-duplicate detection
   - Perceptual hashing
   - Class-wise redundancy statistics

5. **Dataset Integrity**
   - Corrupt image detection
   - Invalid dimensions
   - Unexpected formats
   - File extension mismatches

6. **Statistical Outlier Detection**
   - Interquartile range (IQR)
   - Robust Z-score
   - Class-wise outlier statistics

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/DQVision.git
cd DQVision
