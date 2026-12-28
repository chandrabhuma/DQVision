
import os
import numpy as np
import pandas as pd

from PIL import Image
from tqdm.auto import tqdm


class OutlierAnalyzer:
    """
    Image-level statistical outlier detection.

    Metrics:
    1. Intensity mean
    2. Intensity standard deviation
    3. Histogram entropy
    4. File size
    5. Resolution
    6. Aspect ratio

    Methods:
    1. IQR
    2. Robust Z-score using MAD

    Outlier detection is performed independently
    within each class.
    """

    def __init__(
        self,
        dataset_path,
        iqr_multiplier=1.5,
        robust_z_threshold=3.5
    ):

        self.dataset_path = dataset_path
        self.iqr_multiplier = iqr_multiplier
        self.robust_z_threshold = robust_z_threshold

        self.results = None
        self.outlier_results = None
        self.class_summary = None

        self.metrics = [
            "Intensity_Mean",
            "Intensity_Std",
            "Histogram_Entropy",
            "File_Size_KB",
            "Resolution",
            "Aspect_Ratio"
        ]

    # --------------------------------------------------
    # 1. Collect image files
    # --------------------------------------------------

    def _get_image_files(self):

        extensions = (
            ".jpg", ".jpeg", ".png",
            ".bmp", ".tif", ".tiff", ".webp"
        )

        records = []

        for class_name in sorted(os.listdir(self.dataset_path)):

            class_path = os.path.join(
                self.dataset_path, class_name
            )

            if not os.path.isdir(class_path):
                continue

            for filename in sorted(os.listdir(class_path)):

                if filename.lower().endswith(extensions):

                    records.append({
                        "Class": class_name,
                        "Filename": filename,
                        "Path": os.path.join(
                            class_path, filename
                        )
                    })

        return records

    # --------------------------------------------------
    # 2. Extract image-level statistical features
    # --------------------------------------------------

    def extract_features(self):

        records = self._get_image_files()

        feature_records = []

        for item in tqdm(
            records,
            desc="Extracting outlier features"
        ):

            filepath = item["Path"]

            try:

                with Image.open(filepath) as img:

                    img.load()

                    gray = np.asarray(
                        img.convert("L"),
                        dtype=np.float64
                    )

                    width, height = img.size

                    mean = np.mean(gray)
                    std = np.std(gray)

                    hist, _ = np.histogram(
                        gray,
                        bins=64,
                        range=(0, 256)
                    )

                    probabilities = hist / hist.sum()

                    probabilities = probabilities[
                        probabilities > 0
                    ]

                    entropy = -np.sum(
                        probabilities * np.log2(probabilities)
                    )

                    file_size = (
                        os.path.getsize(filepath) / 1024
                    )

                    feature_records.append({

                        "Class": item["Class"],
                        "Filename": item["Filename"],
                        "Path": filepath,

                        "Width": width,
                        "Height": height,

                        "Resolution": width * height,

                        "Aspect_Ratio": (
                            width / height
                            if height else np.nan
                        ),

                        "File_Size_KB": file_size,

                        "Intensity_Mean": mean,
                        "Intensity_Std": std,

                        "Histogram_Entropy": entropy

                    })

            except Exception as e:

                print(f"Error processing {filepath}: {e}")

        self.results = pd.DataFrame(feature_records)

        return self.results

    # --------------------------------------------------
    # 3. IQR-based outlier detection
    # --------------------------------------------------

    def _iqr_flags(self, values):

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - self.iqr_multiplier * iqr
        upper = q3 + self.iqr_multiplier * iqr

        return (values < lower) | (values > upper)

    # --------------------------------------------------
    # 4. Robust Z-score using MAD
    # --------------------------------------------------

    def _robust_zscore(self, values):

        median = values.median()

        mad = np.median(
            np.abs(values.dropna().values - median)
        )

        if mad == 0 or not np.isfinite(mad):

            return pd.Series(
                np.nan,
                index=values.index
            )

        return (
            0.6745 * (values - median) / mad
        )

    # --------------------------------------------------
    # 5. Perform class-wise outlier detection
    # --------------------------------------------------

    def detect_outliers(self):

        if self.results is None:
            self.extract_features()

        df = self.results.copy()

        for metric in self.metrics:

            df[f"{metric}_IQR"] = False
            df[f"{metric}_RobustZ"] = False
            df[f"{metric}_RobustZ_Score"] = np.nan

        for class_name, indices in df.groupby("Class").groups.items():

            for metric in self.metrics:

                values = df.loc[indices, metric]

                iqr_flags = self._iqr_flags(values)

                robust_scores = self._robust_zscore(values)

                robust_flags = (
                    robust_scores.abs()
                    > self.robust_z_threshold
                ).fillna(False)

                df.loc[
                    indices, f"{metric}_IQR"
                ] = iqr_flags.values

                df.loc[
                    indices, f"{metric}_RobustZ"
                ] = robust_flags.values

                df.loc[
                    indices, f"{metric}_RobustZ_Score"
                ] = robust_scores.values

        iqr_columns = [
            f"{metric}_IQR" for metric in self.metrics
        ]

        robust_columns = [
            f"{metric}_RobustZ" for metric in self.metrics
        ]

        df["IQR_Outlier_Count"] = df[
            iqr_columns
        ].sum(axis=1)

        df["RobustZ_Outlier_Count"] = df[
            robust_columns
        ].sum(axis=1)

        df["IQR_Outlier"] = (
            df["IQR_Outlier_Count"] > 0
        )

        df["RobustZ_Outlier"] = (
            df["RobustZ_Outlier_Count"] > 0
        )

        df["Any_Outlier"] = (
            df["IQR_Outlier"] | df["RobustZ_Outlier"]
        )

        self.outlier_results = df

        return df

    # --------------------------------------------------
    # 6. Class-wise outlier summary
    # --------------------------------------------------

    def class_statistics(self):

        if self.outlier_results is None:
            self.detect_outliers()

        records = []

        for class_name, group in self.outlier_results.groupby("Class"):

            total = len(group)

            records.append({

                "Class": class_name,

                "Total_Images": total,

                "IQR_Outliers": int(
                    group["IQR_Outlier"].sum()
                ),

                "RobustZ_Outliers": int(
                    group["RobustZ_Outlier"].sum()
                ),

                "Any_Outliers": int(
                    group["Any_Outlier"].sum()
                ),

                "Outlier_Percentage": (
                    group["Any_Outlier"].sum()
                    / total * 100 if total else 0
                )

            })

        self.class_summary = pd.DataFrame(records)

        return self.class_summary

    # --------------------------------------------------
    # 7. Metric-wise outlier summary
    # --------------------------------------------------

    def metric_statistics(self):

        if self.outlier_results is None:
            self.detect_outliers()

        records = []

        for metric in self.metrics:

            records.append({

                "Metric": metric,

                "IQR_Outliers": int(
                    self.outlier_results[
                        f"{metric}_IQR"
                    ].sum()
                ),

                "RobustZ_Outliers": int(
                    self.outlier_results[
                        f"{metric}_RobustZ"
                    ].sum()
                )

            })

        return pd.DataFrame(records)

    # --------------------------------------------------
    # 8. Print report
    # --------------------------------------------------

    def summary(self):

        if self.outlier_results is None:
            self.detect_outliers()

        classwise = self.class_statistics()

        metricwise = self.metric_statistics()

        total = len(self.outlier_results)

        print("\nDQVision OUTLIER ANALYSIS")
        print("=" * 75)

        print(f"\nTotal images analyzed: {total}")

        print(
            "\nImages flagged by IQR:",
            int(self.outlier_results["IQR_Outlier"].sum())
        )

        print(
            "Images flagged by Robust Z-score:",
            int(self.outlier_results["RobustZ_Outlier"].sum())
        )

        print(
            "Images flagged by either method:",
            int(self.outlier_results["Any_Outlier"].sum())
        )

        print("\nClass-wise outlier statistics:")
        print(classwise.to_string(index=False))

        print("\nMetric-wise outlier statistics:")
        print(metricwise.to_string(index=False))

    # --------------------------------------------------
    # 9. Export CSV reports
    # --------------------------------------------------

    def export_reports(self, output_dir):

        os.makedirs(output_dir, exist_ok=True)

        if self.outlier_results is None:
            self.detect_outliers()

        classwise = self.class_statistics()
        metricwise = self.metric_statistics()

        flagged = self.outlier_results[
            self.outlier_results["Any_Outlier"]
        ].copy()

        reports = {

            "image_outlier_details.csv":
                self.outlier_results,

            "flagged_outlier_images.csv":
                flagged,

            "classwise_outliers.csv":
                classwise,

            "metricwise_outliers.csv":
                metricwise

        }

        for filename, dataframe in reports.items():

            filepath = os.path.join(
                output_dir, filename
            )

            dataframe.to_csv(
                filepath,
                index=False
            )

            print(f"Saved: {filepath}")

        return output_dir
