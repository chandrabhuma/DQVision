
import os
import numpy as np
import pandas as pd

from collections import Counter


class DatasetQuality:

    def __init__(self, dataset_path):

        self.dataset_path = dataset_path

        if not os.path.isdir(dataset_path):
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        self.extensions = (
            ".jpg", ".jpeg", ".png",
            ".bmp", ".tif", ".tiff", ".webp"
        )

        self.classes = sorted([
            d for d in os.listdir(dataset_path)
            if os.path.isdir(
                os.path.join(dataset_path, d)
            )
        ])

        self.class_counts = {}

        for cls in self.classes:

            folder = os.path.join(
                dataset_path, cls
            )

            images = [
                f for f in os.listdir(folder)
                if f.lower().endswith(self.extensions)
                and os.path.isfile(
                    os.path.join(folder, f)
                )
            ]

            self.class_counts[cls] = len(images)

        self.total_images = sum(
            self.class_counts.values()
        )

        self.num_classes = len(self.classes)

        if self.total_images == 0:
            raise ValueError("No images found.")

    def basic_statistics(self):

        counts = np.array(
            list(self.class_counts.values()),
            dtype=float
        )

        probabilities = counts / counts.sum()

        # Class imbalance ratio
        imbalance_ratio = counts.max() / counts.min()

        # Shannon entropy
        entropy = -np.sum(
            probabilities * np.log(probabilities)
        )

        # Normalized entropy
        normalized_entropy = (
            entropy / np.log(self.num_classes)
            if self.num_classes > 1 else 0.0
        )

        # Gini index
        gini = 1 - np.sum(probabilities ** 2)

        # Coefficient of variation
        cv = counts.std() / counts.mean()

        # Effective number of classes
        effective_classes = np.exp(entropy)

        results = {
            "Total Images": self.total_images,
            "Number of Classes": self.num_classes,
            "Minimum Class Count": int(counts.min()),
            "Maximum Class Count": int(counts.max()),
            "Imbalance Ratio": imbalance_ratio,
            "Class Entropy": entropy,
            "Normalized Class Entropy": normalized_entropy,
            "Gini Index": gini,
            "Coefficient of Variation": cv,
            "Effective Number of Classes": effective_classes
        }

        return results

    def class_distribution(self):

        df = pd.DataFrame({
            "Class": list(self.class_counts.keys()),
            "Images": list(self.class_counts.values())
        })

        df["Percentage"] = (
            df["Images"] / self.total_images * 100
        )

        return df

    def summary(self):

        print("=" * 55)
        print("DQVision: DATASET QUALITY SUMMARY")
        print("=" * 55)

        print("\nDataset:", self.dataset_path)

        print("\nClass Distribution:")
        print(self.class_distribution().to_string(
            index=False
        ))

        print("\nStatistical Metrics:")

        for key, value in self.basic_statistics().items():

            if isinstance(value, float):
                print(f"{key:<35}: {value:.5f}")
            else:
                print(f"{key:<35}: {value}")

        print("=" * 55)
