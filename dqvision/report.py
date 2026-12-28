
import os
import html
import json
import pandas as pd

from datetime import datetime


class DatasetQualityReport:
    """
    Generate a consolidated HTML dataset quality report.

    Inputs are pandas DataFrames or dictionaries produced
    by DQVision analysis modules.

    Generated report includes:
    - Dataset overview
    - Class distribution
    - Image properties
    - Pixel statistics
    - Pixel diversity
    - Redundancy
    - Integrity
    - Outliers
    - Visualization plots
    """

    def __init__(
        self,
        output_dir,
        plots_dir=None,
        report_name="DQVision_Dataset_Quality_Report.html"
    ):

        self.output_dir = output_dir

        self.plots_dir = plots_dir or os.path.join(
            output_dir, "plots"
        )

        self.report_name = report_name

        os.makedirs(self.output_dir, exist_ok=True)

    # --------------------------------------------------
    # 1. Convert input to DataFrame
    # --------------------------------------------------

    @staticmethod
    def _to_dataframe(data):

        if data is None:
            return pd.DataFrame()

        if isinstance(data, pd.DataFrame):
            return data.copy()

        if isinstance(data, dict):
            return pd.DataFrame(
                list(data.items()),
                columns=["Metric", "Value"]
            )

        return pd.DataFrame(data)

    # --------------------------------------------------
    # 2. Format DataFrame as HTML
    # --------------------------------------------------

    def _table(self, data, max_rows=100):

        df = self._to_dataframe(data)

        if df.empty:
            return "<p class='empty'>No data available.</p>"

        display_df = df.head(max_rows).copy()

        return display_df.to_html(
            index=False,
            border=0,
            classes="data-table",
            escape=True,
            na_rep="N/A"
        )

    # --------------------------------------------------
    # 3. Create visualization HTML
    # --------------------------------------------------

    def _image(self, filename, caption):

        filepath = os.path.join(
            self.plots_dir, filename
        )

        if not os.path.exists(filepath):
            return ""

        relative_path = os.path.relpath(
            filepath, self.output_dir
        ).replace("\\", "/")

        return f"""
        <div class="plot-card">
            <h3>{html.escape(caption)}</h3>
            <img src="{html.escape(relative_path)}"
                 alt="{html.escape(caption)}">
        </div>
        """

    # --------------------------------------------------
    # 4. Metric cards
    # --------------------------------------------------

    @staticmethod
    def _metric_card(label, value):

        return f"""
        <div class="metric-card">
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-label">{html.escape(label)}</div>
        </div>
        """

    # --------------------------------------------------
    # 5. Build report
    # --------------------------------------------------

    def generate_report(
        self,
        dataset_stats=None,
        class_distribution=None,
        image_properties=None,
        pixel_metrics=None,
        intra_diversity=None,
        inter_diversity=None,
        redundancy_summary=None,
        redundancy_classwise=None,
        integrity_summary=None,
        integrity_classwise=None,
        outlier_classwise=None,
        outlier_metricwise=None
    ):

        # Convert all inputs
        dataset_stats = self._to_dataframe(dataset_stats)
        class_distribution = self._to_dataframe(class_distribution)
        image_properties = self._to_dataframe(image_properties)
        pixel_metrics = self._to_dataframe(pixel_metrics)
        intra_diversity = self._to_dataframe(intra_diversity)
        inter_diversity = self._to_dataframe(inter_diversity)
        redundancy_summary = self._to_dataframe(redundancy_summary)
        redundancy_classwise = self._to_dataframe(redundancy_classwise)
        integrity_summary = self._to_dataframe(integrity_summary)
        integrity_classwise = self._to_dataframe(integrity_classwise)
        outlier_classwise = self._to_dataframe(outlier_classwise)
        outlier_metricwise = self._to_dataframe(outlier_metricwise)

        # --------------------------------------------------
        # Dataset overview cards
        # --------------------------------------------------

        total_images = (
            int(class_distribution["Images"].sum())
            if "Images" in class_distribution.columns
            else "N/A"
        )

        number_classes = (
            len(class_distribution)
            if not class_distribution.empty
            else "N/A"
        )

        valid_images = "N/A"

        if "Value" in integrity_summary.columns:
            integrity_lookup = dict(zip(
                integrity_summary["Metric"],
                integrity_summary["Value"]
            ))

            valid_images = integrity_lookup.get(
                "Valid_Images", "N/A"
            )

        outlier_images = "N/A"

        if "Any_Outliers" in outlier_classwise.columns:
            outlier_images = int(
                outlier_classwise["Any_Outliers"].sum()
            )

        duplicate_groups = "N/A"

        if "Value" in redundancy_summary.columns:
            redundancy_lookup = dict(zip(
                redundancy_summary["Metric"],
                redundancy_summary["Value"]
            ))

            duplicate_groups = redundancy_lookup.get(
                "Exact_Duplicate_Groups", "N/A"
            )

        overview_cards = "".join([
            self._metric_card("Total Images", total_images),
            self._metric_card("Number of Classes", number_classes),
            self._metric_card("Valid Images", valid_images),
            self._metric_card("Outlier Images", outlier_images),
            self._metric_card("Exact Duplicate Groups", duplicate_groups)
        ])

        # --------------------------------------------------
        # Visualization section
        # --------------------------------------------------

        plot_definitions = [
            ("class_distribution.png", "Class Distribution"),
            ("image_properties.png", "Image Properties"),
            ("pixel_intensity_distributions.png", "Pixel Intensity Distributions"),
            ("intra_class_diversity.png", "Intra-Class Pixel Diversity"),
            ("inter_class_diversity.png", "Inter-Class Pixel Diversity"),
            ("classwise_redundancy.png", "Class-wise Redundancy"),
            ("integrity_assessment.png", "Dataset Integrity"),
            ("classwise_outliers.png", "Class-wise Outliers"),
            ("outlier_metric_comparison.png", "Outlier Metric Comparison")
        ]

        plots_html = "".join(
            self._image(filename, caption)
            for filename, caption in plot_definitions
        )

        # --------------------------------------------------
        # HTML report
        # --------------------------------------------------

        generated_time = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        sections = [
            ("Dataset Overview", self._table(dataset_stats)),
            ("Class Distribution", self._table(class_distribution)),
            ("Image Properties", self._table(image_properties)),
            ("Pixel Intensity Statistics", self._table(pixel_metrics)),
            ("Intra-Class Diversity", self._table(intra_diversity)),
            ("Inter-Class Diversity", self._table(inter_diversity)),
            ("Redundancy Summary", self._table(redundancy_summary)),
            ("Class-wise Redundancy", self._table(redundancy_classwise)),
            ("Integrity Summary", self._table(integrity_summary)),
            ("Class-wise Integrity", self._table(integrity_classwise)),
            ("Class-wise Outliers", self._table(outlier_classwise)),
            ("Metric-wise Outliers", self._table(outlier_metricwise))
        ]

        sections_html = ""

        for heading, content in sections:

            sections_html += f"""
            <section>
                <h2>{html.escape(heading)}</h2>
                {content}
            </section>
            """

        report_html = f"""
<!DOCTYPE html>
<html lang="en">

<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>DQVision Dataset Quality Report</title>

<style>

body {{
    font-family: Arial, sans-serif;
    background: #f4f6f9;
    color: #263238;
    margin: 0;
    padding: 0;
}}

header {{
    background: #183153;
    color: white;
    padding: 35px 6%;
}}

header h1 {{
    margin: 0;
    font-size: 30px;
}}

header p {{
    color: #d7e3f4;
    margin-bottom: 0;
}}

main {{
    max-width: 1250px;
    margin: 30px auto;
    padding: 0 20px;
}}

section {{
    background: white;
    margin-bottom: 25px;
    padding: 25px;
    border-radius: 9px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    overflow-x: auto;
}}

h2 {{
    color: #183153;
    border-bottom: 2px solid #e5eaf0;
    padding-bottom: 12px;
    margin-top: 0;
}}

.metric-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 15px;
    margin-bottom: 25px;
}}

.metric-card {{
    background: white;
    border-radius: 9px;
    padding: 22px 15px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}}

.metric-value {{
    font-size: 27px;
    font-weight: bold;
    color: #245b91;
}}

.metric-label {{
    margin-top: 8px;
    color: #657487;
    font-size: 13px;
}}

.data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}}

.data-table th {{
    background: #eaf0f7;
    color: #183153;
    padding: 11px;
    text-align: left;
}}

.data-table td {{
    padding: 10px;
    border-bottom: 1px solid #e8edf2;
}}

.data-table tr:nth-child(even) {{
    background: #f8fafc;
}}

.plot-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
    gap: 20px;
}}

.plot-card {{
    border: 1px solid #e5eaf0;
    border-radius: 8px;
    padding: 15px;
    margin-bottom: 15px;
}}

.plot-card h3 {{
    font-size: 16px;
    color: #183153;
}}

.plot-card img {{
    width: 100%;
    height: auto;
    display: block;
}}

.empty {{
    color: #7b8794;
    font-style: italic;
}}

footer {{
    text-align: center;
    color: #758195;
    padding: 25px;
    font-size: 13px;
}}

@media(max-width: 600px) {{
    header h1 {{
        font-size: 23px;
    }}

    .plot-grid {{
        grid-template-columns: 1fr;
    }}
}}

</style>
</head>

<body>

<header>
    <h1>DQVision</h1>
    <p>Dataset Quality Assessment for Computer Vision</p>
    <p>Comprehensive Dataset Quality Report</p>
    <p>Generated: {generated_time}</p>
</header>

<main>

<section>
    <h2>Dataset Quality Overview</h2>
    <div class="metric-grid">
        {overview_cards}
    </div>
</section>

<section>
    <h2>Visual Analysis</h2>
    <div class="plot-grid">
        {plots_html}
    </div>
</section>

{sections_html}

</main>

<footer>
    Generated using DQVision | Version 0.1.0
</footer>

</body>
</html>
"""

        output_path = os.path.join(
            self.output_dir,
            self.report_name
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(report_html)

        print("\nDQVision HTML report generated successfully.")
        print("Report:", output_path)

        return output_path
