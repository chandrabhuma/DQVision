
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class DatasetVisualizer:
    """
    DQVision visualization module.

    Generates:
    1. Class distribution
    2. Image dimensions
    3. Image technical properties
    4. Image pixel properties
    5. Pixel intensity distributions
    6. Intra-class diversity
    7. Inter-class diversity
    8. Redundancy analysis
    9. Integrity status dashboard
    10. Outlier analysis
    11. Outlier metric comparison
    """

    def __init__(
        self,
        output_dir,
        dpi=300,
        style="whitegrid"
    ):

        self.output_dir = output_dir
        self.dpi = dpi

        os.makedirs(self.output_dir, exist_ok=True)

        sns.set_theme(style=style)

    # --------------------------------------------------
    # Common save function
    # --------------------------------------------------

    def _save(self, filename):

        filepath = os.path.join(
            self.output_dir, filename
        )

        plt.tight_layout()

        plt.savefig(
            filepath,
            dpi=self.dpi,
            bbox_inches="tight"
        )

        plt.show()
        plt.close()

        print(f"Saved: {filepath}")

    # --------------------------------------------------
    # 1. Class distribution
    # --------------------------------------------------

    def plot_class_distribution(self, dataset_analyzer):

        df = dataset_analyzer.class_distribution()

        classes = df["Class"].tolist()
        counts = df["Images"].tolist()

        fig, ax = plt.subplots(figsize=(9, 5))

        bars = ax.bar(classes, counts)

        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 30,
                f"{int(count):,}",
                ha="center",
                va="bottom",
                fontsize=9
            )

        ax.set_title("Class Distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of Images")
        ax.set_ylim(0, max(counts) * 1.12)

        plt.tight_layout()

        self._save("class_distribution.png")        

    # --------------------------------------------------
    # 2. Image dimensions
    # --------------------------------------------------

    def plot_image_properties(self, properties_df):

        df = properties_df.copy()


        # Figure 1: Image dimensions
        dimension_metrics = [
            m for m in ["Width", "Height"]
            if m in df.columns
        ]

        if dimension_metrics:

            fig, axes = plt.subplots(
                1, len(dimension_metrics),
                figsize=(12, 5)
            )

            if len(dimension_metrics) == 1:
                axes = [axes]

            for ax, metric in zip(axes, dimension_metrics):

                dimension_summary = (
                    df.groupby("Class")[metric]
                    .mean()
                    .reset_index()
                )

                bars = ax.bar(
                    dimension_summary["Class"],
                    dimension_summary[metric]
                )

                ax.set_title(f"{metric} by Class")
                ax.set_xlabel("Class")
                ax.set_ylabel(f"{metric} (pixels)")

                ax.bar_label(
                    bars,
                    labels=[
                        f"{value:.0f}"
                        for value in dimension_summary[metric]
                    ],
                    padding=3,
                    fontsize=9
                )

            plt.suptitle(
                "Image Dimensions",
                fontsize=15,
                fontweight="bold"
            )

            self._save("image_dimensions.png")


        # Figure 2: Technical properties
        if "Resolution" in df.columns and "Aspect_Ratio" in df.columns:

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # Resolution
            resolution_counts = (
                df.groupby("Class")["Resolution"]
                .agg(["min", "max", "nunique"])
                .reset_index()
            )

            axes[0].bar(
                resolution_counts["Class"],
                resolution_counts["min"]
            )

            axes[0].set_title("Image Resolution by Class")
            axes[0].set_xlabel("Class")
            axes[0].set_ylabel("Resolution (pixels)")

            for i, value in enumerate(resolution_counts["min"]):
                axes[0].text(
                    i, value,
                    f"{int(value):,}",
                    ha="center",
                    va="bottom",
                    fontsize=9
                )

            # Aspect ratio
            aspect_counts = (
                df.groupby("Class")["Aspect_Ratio"]
                .mean()
                .reset_index()
            )

            axes[1].bar(
                aspect_counts["Class"],
                aspect_counts["Aspect_Ratio"]
            )

            axes[1].set_title("Image Aspect Ratio by Class")
            axes[1].set_xlabel("Class")
            axes[1].set_ylabel("Aspect Ratio")
            axes[1].set_ylim(0, 1.2)

            for i, value in enumerate(aspect_counts["Aspect_Ratio"]):
                axes[1].text(
                    i, value,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9
                )

            plt.suptitle(
                "Image Technical Properties",
                fontsize=15,
                fontweight="bold"
            )

            self._save("image_technical_properties.png")
        

        # Figure 3: File size
        if "File_Size_KB" in df.columns:

            plt.figure(figsize=(9, 5))

            sns.boxplot(
                data=df,
                x="Class",
                y="File_Size_KB"
            )

            plt.title("Image File Size Distribution")
            plt.xlabel("Class")
            plt.ylabel("File Size (KB)")

            self._save("image_file_size.png")

        # Figure 4: Pixel statistics, if available
        pixel_columns = [
            m for m in [
                "Pixel_Mean",
                "Pixel_Std",
                "Gray_Mean",
                "Gray_Std"
            ]
            if m in df.columns
        ]

        # Avoid plotting duplicate aliases
        if "Pixel_Mean" in pixel_columns and "Gray_Mean" in pixel_columns:
            pixel_columns.remove("Gray_Mean")

        if "Pixel_Std" in pixel_columns and "Gray_Std" in pixel_columns:
            pixel_columns.remove("Gray_Std")

        if pixel_columns:

            fig, axes = plt.subplots(
                1,
                len(pixel_columns),
                figsize=(6 * len(pixel_columns), 5)
            )

            if len(pixel_columns) == 1:
                axes = [axes]

            for ax, metric in zip(
                axes, pixel_columns
            ):

                sns.boxplot(
                    data=df,
                    x="Class",
                    y=metric,
                    ax=ax
                )

                ax.set_title(f"{metric} Distribution")
                ax.set_xlabel("Class")
                ax.set_ylabel(metric)

            plt.suptitle(
                "Image Pixel Properties",
                fontsize=14,
                fontweight="bold"
            )

            self._save("image_pixel_properties.png")

    # --------------------------------------------------
    # 3. Pixel intensity distributions
    # --------------------------------------------------

    def plot_pixel_intensity(self, pixel_df):

        metrics = [
            "Intensity_Mean",
            "Intensity_Std",
            "Intensity_Variance",
            "Histogram_Entropy"
        ]

        available = [
            m for m in metrics if m in pixel_df.columns
        ]

        if not available:
            print("No pixel intensity metrics available.")
            return

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(12, 9)
        )

        axes = axes.flatten()

        for ax, metric in zip(axes, available):

            sns.boxplot(
                data=pixel_df,
                x="Class",
                y=metric,
                ax=ax
            )

            ax.set_title(metric.replace("_", " "))
            ax.set_xlabel("Class")
            ax.set_ylabel(metric.replace("_", " "))

        # Hide unused axes
        for ax in axes[len(available):]:
            ax.set_visible(False)

        plt.suptitle(
            "Pixel Intensity Distributions",
            fontsize=15,
            fontweight="bold"
        )

        self._save("pixel_intensity_distributions.png")

    # --------------------------------------------------
    # 4. Intra-class diversity
    # --------------------------------------------------

    def plot_intra_class_diversity(self, diversity_df):

        if diversity_df.empty:
            print("No intra-class diversity data available.")
            return

        plt.figure(figsize=(9, 5))

        ax = sns.barplot(
            data=diversity_df,
            x="Class",
            y="Mean_Intra_Class_JS_Distance"
        )

        for container in ax.containers:
            ax.bar_label(container, padding=3, fmt="%.3f")

        plt.title("Intra-Class Pixel Diversity")
        plt.ylabel("Mean Jensen-Shannon Distance")
        plt.xlabel("Class")

        self._save("intra_class_diversity.png")

    # --------------------------------------------------
    # 5. Inter-class diversity
    # --------------------------------------------------

    def plot_inter_class_diversity(self, diversity_df):

        if diversity_df.empty:
            print("No inter-class diversity data available.")
            return

        classes = sorted(
            set(diversity_df["Class_1"])
            | set(diversity_df["Class_2"])
        )

        matrix = pd.DataFrame(
            np.nan,
            index=classes,
            columns=classes
        )

        for _, row in diversity_df.iterrows():

            matrix.loc[
                row["Class_1"], row["Class_2"]
            ] = row["JS_Distance"]

            matrix.loc[
                row["Class_2"], row["Class_1"]
            ] = row["JS_Distance"]

        np.fill_diagonal(matrix.values, 0)

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".3f",
            cmap="viridis",
            square=True
        )

        plt.title("Inter-Class Pixel Diversity")
        plt.xlabel("Class")
        plt.ylabel("Class")

        self._save("inter_class_diversity.png")

    # --------------------------------------------------
    # 6. Redundancy analysis
    # --------------------------------------------------

    def plot_redundancy(self, class_summary):

        if class_summary.empty:
            print("No redundancy data available.")
            return

        plt.figure(figsize=(9, 5))

        ax = sns.barplot(
            data=class_summary,
            x="Class",
            y="Near_Duplicate_Image_Percentage"
        )

        for container in ax.containers:
            ax.bar_label(container, padding=3, fmt="%.2f")

        plt.title("Class-wise Near-Duplicate Image Percentage")
        plt.ylabel("Near-Duplicate Images (%)")
        plt.xlabel("Class")

        self._save("classwise_redundancy.png")

    # --------------------------------------------------
    # 7. Integrity status dashboard
    # --------------------------------------------------

    def plot_integrity(self, class_summary):

        df = class_summary.copy()

        if df.empty:
            print("No integrity data available.")
            return

        total = (
            int(df["Total_Images"].sum())
            if "Total_Images" in df.columns else 0
        )

        metrics = [
            ("Valid Images", "Valid_Images"),
            ("Corrupt Images", "Corrupt_Images"),
            ("Invalid Dimensions", "Invalid_Dimensions"),
            ("Extension Mismatches", "Extension_Mismatches")
        ]

        fig, axes = plt.subplots(
            2, 2,
            figsize=(11, 6)
        )

        axes = axes.flatten()

        for ax, (label, column) in zip(axes, metrics):

            value = (
                int(df[column].fillna(0).sum())
                if column in df.columns else 0
            )

            percentage = (
                100 * value / total if total > 0 else 0
            )

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.text(
                0.5, 0.70,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=25,
                fontweight="bold",
                color="#245B91"
            )

            ax.text(
                0.5, 0.39,
                label,
                ha="center",
                va="center",
                fontsize=12
            )

            ax.text(
                0.5, 0.16,
                f"{percentage:.2f}% of dataset",
                ha="center",
                va="center",
                fontsize=9,
                color="dimgray"
            )

            ax.set_facecolor("#F1F5F9")

        plt.suptitle(
            "Dataset Integrity Status",
            fontsize=15,
            fontweight="bold"
        )

        self._save("integrity_assessment.png")

    # --------------------------------------------------
    # 8. Outlier analysis
    # --------------------------------------------------

    def plot_outliers(self, class_summary):

        if class_summary.empty:
            print("No outlier data available.")
            return

        plt.figure(figsize=(9, 5))

        ax = sns.barplot(
            data=class_summary,
            x="Class",
            y="Outlier_Percentage"
        )

        for container in ax.containers:
            ax.bar_label(container, padding=3, fmt="%.2f")

        plt.title("Class-wise Statistical Outliers")
        plt.ylabel("Outlier Images (%)")
        plt.xlabel("Class")

        self._save("classwise_outliers.png")

    # --------------------------------------------------
    # 9. Outlier metric analysis
    # --------------------------------------------------


    def plot_outlier_metrics(self, metric_summary):

        if metric_summary.empty:
            print("No outlier data available.")
            return

        plot_df = metric_summary.melt(
            id_vars="Metric",
            value_vars=[
                "IQR_Outliers",
                "RobustZ_Outliers"
            ],
            var_name="Method",
            value_name="Outlier_Count"
        )

        # Improve metric labels
        label_map = {
            "Intensity_Mean": "Intensity Mean",
            "Intensity_Std": "Intensity Std",
            "Histogram_Entropy": "Histogram Entropy",
            "File_Size_KB": "File Size",
            "Resolution": "Resolution",
            "Aspect_Ratio": "Aspect Ratio"
        }

        plot_df["Metric"] = plot_df["Metric"].replace(
            label_map
        )

        plot_df["Method"] = plot_df["Method"].replace({
            "IQR_Outliers": "IQR",
            "RobustZ_Outliers": "Robust Z-score"
        })

        plt.figure(figsize=(12, 6))

        ax = sns.barplot(
            data=plot_df,
            x="Metric",
            y="Outlier_Count",
            hue="Method"
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                padding=2,
                fmt="%.0f",
                fontsize=9
            )

        plt.title(
            "Metric-wise Outlier Detection",
            fontsize=15,
            fontweight="bold"
        )

        plt.xlabel("Image Quality Metric")
        plt.ylabel("Number of Flagged Images")

        plt.xticks(rotation=15, ha="right")
        plt.legend(title="Detection Method")

        self._save("outlier_metric_comparison.png")

    # --------------------------------------------------
    # 10. Generate available plots
    # --------------------------------------------------

    def generate_report(self, **dataframes):

        plot_methods = {
            "dataset_analyzer": self.plot_class_distribution,
            "image_properties": self.plot_image_properties,
            "pixel_metrics": self.plot_pixel_intensity,
            "intra_diversity": self.plot_intra_class_diversity,
            "inter_diversity": self.plot_inter_class_diversity,
            "redundancy": self.plot_redundancy,
            "integrity": self.plot_integrity,
            "outliers": self.plot_outliers,
            "outlier_metrics": self.plot_outlier_metrics
        }

        for key, method in plot_methods.items():

            if key not in dataframes:
                continue

            print(f"\nGenerating {key} visualization...")

            method(dataframes[key])

        print("\nDQVision visualization generation completed.")
        print("Output directory:", self.output_dir)
