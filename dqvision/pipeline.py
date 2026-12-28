
import os
import pandas as pd

from .dataset import DatasetQuality
from .image_properties import ImageProperties
from .pixel_diversity import PixelDiversity
from .redundancy import RedundancyAnalyzer
from .integrity import IntegrityAnalyzer
from .outliers import OutlierAnalyzer
from .visualization import DatasetVisualizer
from .pdf_report import DatasetQualityPDF


class DQVision:

    def __init__(
        self,
        dataset_path,
        output_dir="DQVision_Output",
        dpi=300,
        pixel_bins=64,
        max_pairs=50000,
        random_state=42,
        phash_threshold=5,
        generate_plots=True,
        generate_pdf=True,
        export_csv=True
    ):

        self.dataset_path = os.path.abspath(dataset_path)
        self.output_dir = os.path.abspath(output_dir)

        self.dpi = dpi
        self.pixel_bins = pixel_bins
        self.max_pairs = max_pairs
        self.random_state = random_state
        self.phash_threshold = phash_threshold

        self.generate_plots = generate_plots
        self.generate_pdf = generate_pdf
        self.export_csv = export_csv

        self.plots_dir = os.path.join(self.output_dir, "plots")
        self.reports_dir = os.path.join(self.output_dir, "reports")
        self.csv_dir = os.path.join(self.output_dir, "csv")

        for directory in [
            self.output_dir,
            self.plots_dir,
            self.reports_dir,
            self.csv_dir
        ]:
            os.makedirs(directory, exist_ok=True)

        self.results = {}
        self.pdf_path = None

        if not os.path.isdir(self.dataset_path):
            raise FileNotFoundError(
                f"Dataset directory not found: {self.dataset_path}"
            )

    def _save_csv(self, name, dataframe):

        if isinstance(dataframe, pd.DataFrame):
            filepath = os.path.join(
                self.csv_dir,
                f"{name}.csv"
            )
            dataframe.to_csv(filepath, index=False)
            print(f"Saved CSV: {filepath}")

        elif isinstance(dataframe, dict):
            filepath = os.path.join(
                self.csv_dir,
                f"{name}.csv"
            )
            pd.DataFrame(
                list(dataframe.items()),
                columns=["Metric", "Value"]
            ).to_csv(filepath, index=False)

            print(f"Saved CSV: {filepath}")

    def run(self):

        print("\n" + "=" * 70)
        print("DQVision: AUTOMATED DATASET QUALITY ASSESSMENT")
        print("=" * 70)

        print("\nDataset:", self.dataset_path)
        print("Output:", self.output_dir)

        # --------------------------------------------------
        # 1. DATASET STATISTICS
        # --------------------------------------------------

        print("\n[1/6] Dataset statistics")

        dataset = DatasetQuality(self.dataset_path)

        dataset_stats = dataset.basic_statistics()
        class_distribution = dataset.class_distribution()

        self.results["dataset_stats"] = dataset_stats
        self.results["class_distribution"] = class_distribution
        self.results["dataset_analyzer"] = dataset

        # --------------------------------------------------
        # 2. IMAGE PROPERTIES
        # --------------------------------------------------

        print("\n[2/6] Image properties")

        image_analyzer = ImageProperties(self.dataset_path)
        image_properties = image_analyzer.analyze()

        self.results["image_properties"] = image_properties

        # --------------------------------------------------
        # 3. PIXEL DIVERSITY
        # --------------------------------------------------

        print("\n[3/6] Pixel statistics and diversity")

        pixel_analyzer = PixelDiversity(
            self.dataset_path,
            bins=self.pixel_bins,
            max_pairs=self.max_pairs,
            random_state=self.random_state
        )

        pixel_analyzer.extract_histograms()

        pixel_metrics = pixel_analyzer.image_metrics.copy()
        intra_diversity = pixel_analyzer.intra_class_diversity()
        inter_diversity = pixel_analyzer.inter_class_diversity()

        self.results["pixel_metrics"] = pixel_metrics
        self.results["intra_diversity"] = intra_diversity
        self.results["inter_diversity"] = inter_diversity

        # --------------------------------------------------
        # 4. REDUNDANCY
        # --------------------------------------------------

        print("\n[4/6] Redundancy analysis")

        redundancy_analyzer = RedundancyAnalyzer(
            self.dataset_path,
            threshold=self.phash_threshold,
            random_state=self.random_state
        )

        redundancy_analyzer.analyze()

        redundancy_summary = redundancy_analyzer.get_summary()
        redundancy_classwise = (
            redundancy_analyzer.calculate_class_statistics()
        )

        self.results["redundancy_summary"] = redundancy_summary
        self.results["redundancy_classwise"] = redundancy_classwise

        # --------------------------------------------------
        # 5. DATA INTEGRITY
        # --------------------------------------------------

        print("\n[5/6] Dataset integrity")

        integrity_analyzer = IntegrityAnalyzer(self.dataset_path)

        integrity_analyzer.analyze()

        integrity_summary = integrity_analyzer.get_summary()
        integrity_classwise = integrity_analyzer.class_statistics()

        self.results["integrity_summary"] = integrity_summary
        self.results["integrity_classwise"] = integrity_classwise

        # --------------------------------------------------
        # 6. STATISTICAL OUTLIERS
        # --------------------------------------------------

        print("\n[6/6] Statistical outlier analysis")

        outlier_analyzer = OutlierAnalyzer(self.dataset_path)

        outlier_analyzer.detect_outliers()

        outlier_classwise = outlier_analyzer.class_statistics()
        outlier_metricwise = outlier_analyzer.metric_statistics()

        self.results["outlier_classwise"] = outlier_classwise
        self.results["outlier_metricwise"] = outlier_metricwise

        # Retain analyzer objects for further inspection
        self.results["pixel_analyzer"] = pixel_analyzer
        self.results["redundancy_analyzer"] = redundancy_analyzer
        self.results["integrity_analyzer"] = integrity_analyzer
        self.results["outlier_analyzer"] = outlier_analyzer
        self.results["image_analyzer"] = image_analyzer

        # --------------------------------------------------
        # CSV EXPORT
        # --------------------------------------------------

        if self.export_csv:

            print("\nExporting CSV results...")

            for name, value in self.results.items():

                if name.endswith("_analyzer"):
                    continue

                self._save_csv(name, value)

        # --------------------------------------------------
        # VISUALIZATIONS
        # --------------------------------------------------

        if self.generate_plots:

            print("\nGenerating visualizations...")

            visualizer = DatasetVisualizer(
                output_dir=self.plots_dir,
                dpi=self.dpi
            )

            visualizer.generate_report(
                dataset_analyzer=dataset,
                image_properties=image_properties,
                pixel_metrics=pixel_metrics,
                intra_diversity=intra_diversity,
                inter_diversity=inter_diversity,
                redundancy=redundancy_classwise,
                integrity=integrity_classwise,
                outliers=outlier_classwise,
                outlier_metrics=outlier_metricwise
            )

            self.results["visualizer"] = visualizer

        # --------------------------------------------------
        # PDF REPORT
        # --------------------------------------------------

        if self.generate_pdf:

            print("\nGenerating professional PDF report...")

            report_name = "DQVision_Dataset_Quality_Report.pdf"

            pdf_generator = DatasetQualityPDF(
                output_dir=self.reports_dir,
                plots_dir=self.plots_dir,
                report_name=report_name
            )

            self.pdf_path = pdf_generator.generate_report(
                dataset_stats=dataset_stats,
                class_distribution=class_distribution,
                image_properties=image_properties,
                pixel_metrics=pixel_metrics,
                intra_diversity=intra_diversity,
                inter_diversity=inter_diversity,
                redundancy_summary=redundancy_summary,
                redundancy_classwise=redundancy_classwise,
                integrity_summary=integrity_summary,
                integrity_classwise=integrity_classwise,
                outlier_classwise=outlier_classwise,
                outlier_metricwise=outlier_metricwise
            )

            self.results["pdf_path"] = self.pdf_path

        # --------------------------------------------------
        # COMPLETION SUMMARY
        # --------------------------------------------------

        print("\n" + "=" * 70)
        print("DQVision ASSESSMENT COMPLETED")
        print("=" * 70)

        print("Total images:", dataset_stats["Total Images"])
        print("Classes:", dataset_stats["Number of Classes"])

        print("\nOutput directory:", self.output_dir)

        if self.generate_plots:
            print("Plots directory:", self.plots_dir)

        if self.export_csv:
            print("CSV directory:", self.csv_dir)

        if self.pdf_path:
            print("PDF report:", self.pdf_path)

        print("\nAll requested assessments completed.")

        return self.results
