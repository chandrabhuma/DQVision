
import os
import numpy as np
import pandas as pd

from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    LongTable,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether
)


class DatasetQualityPDF:
    """
    DQVision Professional PDF Report.

    Features:
    - Executive summary
    - Dataset statistics
    - Class distribution
    - Image properties
    - Pixel statistics and diversity
    - Redundancy analysis
    - Dataset integrity
    - Statistical outliers
    - Embedded visualizations
    """

    def __init__(
        self,
        output_dir,
        plots_dir=None,
        report_name="DQVision_Dataset_Quality_Report.pdf"
    ):

        self.output_dir = output_dir

        self.plots_dir = plots_dir or os.path.join(
            output_dir, "plots"
        )

        self.report_name = report_name

        os.makedirs(self.output_dir, exist_ok=True)

        self.styles = getSampleStyleSheet()

        self.styles.add(ParagraphStyle(
            name="DQTitle",
            parent=self.styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=31,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#183153"),
            spaceAfter=12
        ))

        self.styles.add(ParagraphStyle(
            name="DQSubtitle",
            parent=self.styles["Normal"],
            fontSize=12,
            leading=17,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#52677F"),
            spaceAfter=10
        ))

        self.styles.add(ParagraphStyle(
            name="DQSection",
            parent=self.styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#183153"),
            spaceBefore=5,
            spaceAfter=9,
            keepWithNext=True
        ))

        self.styles.add(ParagraphStyle(
            name="DQSubsection",
            parent=self.styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#245B91"),
            spaceBefore=8,
            spaceAfter=5,
            keepWithNext=True
        ))

        self.styles.add(ParagraphStyle(
            name="DQBody",
            parent=self.styles["BodyText"],
            fontSize=9,
            leading=13,
            spaceAfter=7
        ))

        self.styles.add(ParagraphStyle(
            name="DQSmall",
            parent=self.styles["BodyText"],
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#536273")
        ))

        self.styles.add(ParagraphStyle(
            name="DQTableHeader",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7,
            leading=9,
            textColor=colors.white,
            alignment=TA_CENTER
        ))

        self.styles.add(ParagraphStyle(
            name="DQTableCell",
            parent=self.styles["Normal"],
            fontSize=7.5,
            leading=9,
            alignment=TA_CENTER,
            wordWrap="CJK"
        ))

        self.styles.add(ParagraphStyle(
            name="DQCardValue",
            parent=self.styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#245B91")
        ))

        self.styles.add(ParagraphStyle(
            name="DQCardLabel",
            parent=self.styles["Normal"],
            fontSize=7.5,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#52677F")
        ))

    # --------------------------------------------------
    # Data conversion
    # --------------------------------------------------

    @staticmethod
    def _df(data):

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



    @staticmethod
    def _safe_number(value, column=None, metric=None):

        try:
            if pd.isna(value):
                return "N/A"
        except (TypeError, ValueError):
            pass

        count_fields = {
            "Images", "Total_Images", "Valid_Images",
            "Corrupt_Images", "Readable_Images",
            "IQR_Outliers", "RobustZ_Outliers",
            "Any_Outliers", "Near_Duplicate_Pairs",
            "Exact_Duplicate_Groups",
            "Exact_Duplicate_Images_Involved",
            "Unique_Images_In_Near_Duplicate_Pairs",
            "Unique_Images_Involved",
            "Zero_Distance_Pairs",
            "Pairs_Sampled", "Total_Possible_Pairs",
            "Minimum Class Count", "Maximum Class Count",
            "Number of Classes", "Total Images",
            "Width", "Height", "Resolution",
            "Excess_Exact_Copies"
        }

        count_metrics = {
            "Total Images", "Number of Classes",
            "Minimum Class Count", "Maximum Class Count",
            "Total_Images", "Valid_Images",
            "Corrupt_Images", "Readable_Images",
            "Exact_Duplicate_Groups",
            "Exact_Duplicate_Images_Involved",
            "Near_Duplicate_Pairs",
            "Unique_Images_In_Near_Duplicate_Pairs",
            "Cross_Class_Exact_Duplicate_Groups",
            "Cross_Class_Near_Duplicate_Pairs",
            "Zero_Byte_Images", "Invalid_Dimensions",
            "Unexpected_Formats", "Extension_Mismatches",
            "Images_With_EXIF_Metadata",
            "Images_Without_EXIF_Metadata",
            "Duplicate_Filenames_Across_Classes",
            "IQR_Outliers", "RobustZ_Outliers",
            "Any_Outliers", "Total_Possible_Pairs",
            "Pairs_Sampled", "Excess_Exact_Copies"
        }

        if column in count_fields or metric in count_metrics:
            try:
                return f"{int(round(float(value))):,}"
            except (ValueError, TypeError, OverflowError):
                pass

        if isinstance(value, (float, np.floating)):
            value = float(value)

            # Avoid displaying negative zero
            if abs(value) < 0.0005:
                value = 0.0

            return f"{value:,.3f}"

        if isinstance(value, (int, np.integer)):
            return f"{value:,}"

        return str(value)
    

    @staticmethod
    def _lookup(df, metric, default="N/A"):

        if df.empty:
            return default

        if {"Metric", "Value"}.issubset(df.columns):

            matches = df.loc[
                df["Metric"] == metric, "Value"
            ]

            if not matches.empty:
                return matches.iloc[0]

        return default

    # --------------------------------------------------
    # Table formatting
    # --------------------------------------------------


    def _make_table(
        self,
        data,
        max_rows=40,
        font_size=7.5,
        repeat_rows=1
    ):

        df = self._df(data)

        if df.empty:
            return Paragraph(
                "No data available.",
                self.styles["DQSmall"]
            )

        df = df.head(max_rows).copy()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                " ".join(
                    str(x) for x in col
                    if str(x) not in ("", "None")
                )
                for col in df.columns
            ]

        table_data = []

        header = [
            Paragraph(
                str(col).replace("_", " "),
                self.styles["DQTableHeader"]
            )
            for col in df.columns
        ]

        table_data.append(header)

        for row in df.itertuples(index=False, name=None):

            row_data = []

            for col, value in zip(df.columns, row):

                metric = None

                if "Metric" in df.columns:
                    metric_index = list(df.columns).index("Metric")
                    metric = row[metric_index]

                formatted = self._safe_number(
                    value,
                    column=str(col),
                    metric=metric
                )

                row_data.append(
                    Paragraph(
                        formatted,
                        self.styles["DQTableCell"]
                    )
                )

            table_data.append(row_data)

        available_width = 170 * mm

        weights = []

        for col in df.columns:

            name = str(col).lower()

            if any(x in name for x in [
                "filename", "file_1", "file_2", "description"
            ]):
                weights.append(2.5)

            elif any(x in name for x in [
                "class", "metric", "check"
            ]):
                weights.append(1.5)

            else:
                weights.append(1.0)

        total_weight = sum(weights)

        col_widths = [
            available_width * w / total_weight
            for w in weights
        ]

        table = LongTable(
            table_data,
            colWidths=col_widths,
            repeatRows=repeat_rows,
            hAlign="LEFT"
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#183153")),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("GRID", (0, 0), (-1, -1),
             0.35, colors.HexColor("#D5DDE5")),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F1F5F9")]),

            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

            ("ALIGN", (0, 0), (-1, -1), "CENTER"),

            ("LEFTPADDING", (0, 0), (-1, -1), 4),

            ("RIGHTPADDING", (0, 0), (-1, -1), 4),

            ("TOPPADDING", (0, 0), (-1, -1), 4),

            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))

        return table


    # --------------------------------------------------
    # Descriptive statistics in compact long format
    # --------------------------------------------------

    def _class_summary(self, df, metrics):

        df = self._df(df)

        if df.empty or "Class" not in df.columns:
            return pd.DataFrame()

        available = [
            m for m in metrics
            if m in df.columns
        ]

        if not available:
            return pd.DataFrame()

        records = []

        for metric in available:

            grouped = df.groupby("Class")[metric]

            summary = grouped.agg(
                ["mean", "std", "min", "max"]
            ).reset_index()

            for _, row in summary.iterrows():

                records.append({
                    "Class": row["Class"],
                    "Metric": metric.replace("_", " "),
                    "Mean": row["mean"],
                    "Std": row["std"],
                    "Minimum": row["min"],
                    "Maximum": row["max"]
                })

        return pd.DataFrame(records)

    # --------------------------------------------------
    # Select columns for readable tables
    # --------------------------------------------------

    @staticmethod
    def _select_columns(df, columns):

        df = df.copy()

        if df.empty:
            return df

        available = [
            c for c in columns if c in df.columns
        ]

        return df[available]

    # --------------------------------------------------
    # Visualization
    # --------------------------------------------------



    def _add_plot(self, filename, caption):

        filepath = os.path.join(
            self.plots_dir,
            filename
        )

        if not os.path.exists(filepath):
            print("Warning: Plot not found:", filepath)
            return []

        img = Image(filepath)

        max_width = 165 * mm

        # Give the two composite plots more vertical space
        # V1.2.2: Figure-specific sizing
        if filename in [
            "image_dimensions.png",
            "image_technical_properties.png",
            "image_file_size.png",
            "image_pixel_properties.png",
            "pixel_intensity_distributions.png"
        ]:
            max_height = 105 * mm
        else:
            max_height = 75 * mm

        scale = min(
            max_width / img.imageWidth,
            max_height / img.imageHeight
        )

        img.drawWidth = img.imageWidth * scale
        img.drawHeight = img.imageHeight * scale

        return [
            Paragraph(
                caption,
                self.styles["DQSubsection"]
            ),
            img,
            Spacer(1, 3 * mm)
        ]
    
    # --------------------------------------------------
    # Summary cards
    # --------------------------------------------------


    def _summary_cards(self, values):

        cards = []

        count_labels = {
            "Total Images",
            "Classes",
            "Valid Images"
        }

        for label, value in values:

            if label in count_labels:
                display_value = self._safe_number(
                    value, column="Total_Images"
                )
            else:
                display_value = self._safe_number(value)

            card = Table(
                [[Paragraph(
                    display_value,
                    self.styles["DQCardValue"]
                )],
                 [Paragraph(
                    label,
                    self.styles["DQCardLabel"]
                )]],
                colWidths=[32 * mm]
            )

            card.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1),
                 colors.HexColor("#F0F4F8")),
                ("BOX", (0, 0), (-1, -1),
                 0.5, colors.HexColor("#D5DDE5")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]))

            cards.append(card)

        outer = Table(
            [cards],
            colWidths=[34 * mm] * len(cards)
        )

        outer.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ]))

        return outer


    # --------------------------------------------------
    # Page header/footer
    # --------------------------------------------------

    @staticmethod
    def _page_decor(canvas, doc):

        canvas.saveState()

        width, height = A4

        if doc.page > 1:

            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(
                colors.HexColor("#657487")
            )

            canvas.drawString(
                20 * mm,
                height - 12 * mm,
                "DQVision | Dataset Quality Assessment"
            )

            canvas.setStrokeColor(
                colors.HexColor("#D5DDE5")
            )

            canvas.line(
                20 * mm,
                height - 15 * mm,
                width - 20 * mm,
                height - 15 * mm
            )

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(
            colors.HexColor("#657487")
        )

        canvas.drawString(
            20 * mm,
            12 * mm,
            "DQVision | Version 0.1.0"
        )

        canvas.drawRightString(
            width - 20 * mm,
            12 * mm,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    # --------------------------------------------------
    # Main report generator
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

        # Normalize all inputs

        dataset_stats = self._df(dataset_stats)
        class_distribution = self._df(class_distribution)
        image_properties = self._df(image_properties)
        pixel_metrics = self._df(pixel_metrics)
        intra_diversity = self._df(intra_diversity)
        inter_diversity = self._df(inter_diversity)
        redundancy_summary = self._df(redundancy_summary)
        redundancy_classwise = self._df(redundancy_classwise)
        integrity_summary = self._df(integrity_summary)
        integrity_classwise = self._df(integrity_classwise)
        outlier_classwise = self._df(outlier_classwise)
        outlier_metricwise = self._df(outlier_metricwise)

        story = []

        # ==================================================
        # 1. COVER PAGE
        # ==================================================

        story.append(Spacer(1, 32 * mm))

        story.append(Paragraph(
            "DQVision",
            self.styles["DQTitle"]
        ))

        story.append(Paragraph(
            "Dataset Quality Assessment for Computer Vision",
            self.styles["DQSubtitle"]
        ))

        story.append(Spacer(1, 10 * mm))

        story.append(Paragraph(
            "COMPREHENSIVE DATASET QUALITY REPORT",
            ParagraphStyle(
                "CoverSubtitle",
                parent=self.styles["DQSubtitle"],
                fontName="Helvetica-Bold",
                fontSize=13,
                textColor=colors.HexColor("#245B91")
            )
        ))

        story.append(Spacer(1, 15 * mm))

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

        imbalance = self._lookup(
            dataset_stats, "Imbalance Ratio"
        )

        valid_images = self._lookup(
            integrity_summary, "Valid_Images"
        )

        story.append(self._summary_cards([
            ("Total Images", total_images),
            ("Classes", number_classes),
            ("Imbalance Ratio", imbalance),
            ("Valid Images", valid_images)
        ]))

        story.append(Spacer(1, 20 * mm))

        story.append(Paragraph(
            "This report presents an embedding-free assessment "
            "of dataset characteristics, class distribution, "
            "pixel-level diversity, redundancy, data integrity, "
            "and statistical outliers.",
            self.styles["DQBody"]
        ))

        story.append(Spacer(1, 15 * mm))

        story.append(Paragraph(
            "Generated: " + datetime.now().strftime(
                "%d %B %Y, %H:%M"
            ),
            self.styles["DQSmall"]
        ))

        story.append(Paragraph(
            "DQVision Version 0.1.0",
            self.styles["DQSmall"]
        ))

        story.append(PageBreak())

        # ==================================================
        # 2. EXECUTIVE SUMMARY
        # ==================================================

        story.append(Paragraph(
            "1. Executive Summary",
            self.styles["DQSection"]
        ))

        story.append(Paragraph(
            f"The dataset contains <b>{total_images}</b> images "
            f"distributed across <b>{number_classes}</b> classes.",
            self.styles["DQBody"]
        ))

        summary_items = []

        if not class_distribution.empty:

            if {"Class", "Images"}.issubset(
                class_distribution.columns
            ):

                largest = class_distribution.loc[
                    class_distribution["Images"].idxmax()
                ]

                smallest = class_distribution.loc[
                    class_distribution["Images"].idxmin()
                ]

                summary_items.append(
                    f"Largest class: {largest['Class']} "
                    f"({int(largest['Images']):,} images)."
                )

                summary_items.append(
                    f"Smallest class: {smallest['Class']} "
                    f"({int(smallest['Images']):,} images)."
                )

        exact_groups = self._lookup(
            redundancy_summary, "Exact_Duplicate_Groups"
        )

        near_pairs = self._lookup(
            redundancy_summary, "Near_Duplicate_Pairs"
        )

        corrupt = self._lookup(
            integrity_summary, "Corrupt_Images"
        )


        if exact_groups != "N/A":
            summary_items.append(
                f"Exact duplicate groups detected: "
                f"{self._safe_number(exact_groups, column='Exact_Duplicate_Groups')}."
            )

        if near_pairs != "N/A":
            summary_items.append(
                f"Near-duplicate candidate pairs: "
                f"{self._safe_number(near_pairs, column='Near_Duplicate_Pairs')}."
            )

        if corrupt != "N/A":
            summary_items.append(
                f"Corrupt images detected: "
                f"{self._safe_number(corrupt, column='Corrupt_Images')}."
            )


        for item in summary_items:
            story.append(Paragraph(
                "• " + item,
                self.styles["DQBody"]
            ))

        story.append(Paragraph(
            "These indicators summarize different aspects of "
            "dataset quality and should be interpreted together. "
            "They do not independently establish semantic diversity "
            "or model generalization.",
            self.styles["DQBody"]
        ))

        # ==================================================
        # 3. DATASET OVERVIEW
        # ==================================================

        story.append(Paragraph(
            "2. Dataset Overview",
            self.styles["DQSection"]
        ))

        story.append(self._make_table(dataset_stats))

        story.append(Spacer(1, 4 * mm))

        story.append(Paragraph(
            "Class Distribution",
            self.styles["DQSubsection"]
        ))

        story.append(self._make_table(class_distribution))

        story.extend(self._add_plot(
            "class_distribution.png",
            "Figure 1. Class distribution"
        ))

        # ==================================================
        # 4. IMAGE PROPERTIES
        # ==================================================

        

        story.append(Paragraph(
            "3. Image Properties",
            self.styles["DQSection"]
        ))

        story.append(Paragraph(
            "The following table presents class-wise descriptive "
            "statistics in a compact format. Mean, standard "
            "deviation, minimum, and maximum are reported separately "
            "for each image property.",
            self.styles["DQBody"]
        ))

        property_summary = self._class_summary(
            image_properties,
            [
                "Width",
                "Height",
                "Resolution",
                "Aspect_Ratio",
                "File_Size_KB",
                "Pixel_Mean",
                "Pixel_Std",
                "Gray_Mean",
                "Gray_Std"
            ]
        )

        story.append(self._make_table(
            property_summary,
            max_rows=40
        ))
        story.extend(self._add_plot(
            "image_dimensions.png",
            "Image dimensions by class"
        ))

        story.extend(self._add_plot(
            "image_technical_properties.png",
            "Image resolution and aspect ratio"
        ))

        story.extend(self._add_plot(
            "image_file_size.png",
            "Image file size distribution"
        ))

        story.extend(self._add_plot(
            "image_pixel_properties.png",
            "Image pixel intensity statistics"
        ))         

        # ==================================================
        # 5. PIXEL STATISTICS
        # ==================================================

        

        story.append(Paragraph(
            "4. Pixel Statistics and Diversity",
            self.styles["DQSection"]
        ))

        pixel_summary = self._class_summary(
            pixel_metrics,
            [
                "Intensity_Mean",
                "Intensity_Variance",
                "Intensity_Std",
                "Histogram_Entropy"
            ]
        )

        story.append(Paragraph(
            "Pixel intensity statistics describe low-level "
            "grayscale characteristics. They should not be "
            "interpreted as direct measures of semantic or "
            "morphological diversity.",
            self.styles["DQBody"]
        ))

        story.append(self._make_table(
            pixel_summary,
            max_rows=30
        ))

        story.extend(self._add_plot(
            "pixel_intensity_distributions.png",
            "Figure 3. Pixel intensity distributions"
        ))

        # ==================================================
        # 6. INTRA-CLASS DIVERSITY
        # ==================================================

        story.append(Paragraph(
            "Intra-Class Diversity",
            self.styles["DQSubsection"]
        ))

        intra_columns = [
            "Class",
            "Images",
            "Total_Possible_Pairs",
            "Pairs_Sampled",
            "Mean_Intra_Class_JS_Distance",
            "Std_Intra_Class_JS_Distance"
        ]

        story.append(self._make_table(
            self._select_columns(
                intra_diversity,
                intra_columns
            )
        ))

        story.extend(self._add_plot(
            "intra_class_diversity.png",
            "Figure 4. Intra-class pixel histogram diversity"
        ))

        # ==================================================
        # 7. INTER-CLASS DIVERSITY
        # ==================================================

        story.append(Paragraph(
            "Inter-Class Diversity",
            self.styles["DQSubsection"]
        ))

        story.append(self._make_table(inter_diversity))

        story.extend(self._add_plot(
            "inter_class_diversity.png",
            "Figure 5. Inter-class pixel histogram diversity"
        ))

        # ==================================================
        # 8. REDUNDANCY
        # ==================================================

        

        story.append(Paragraph(
            "5. Redundancy Analysis",
            self.styles["DQSection"]
        ))

        story.append(Paragraph(
            "Exact duplicate detection and perceptual-hash "
            "near-duplicate analysis are used to identify repeated "
            "image content. Near-duplicate candidates require "
            "visual verification.",
            self.styles["DQBody"]
        ))

        story.append(self._make_table(redundancy_summary))

        story.append(Paragraph(
            "Class-wise Redundancy",
            self.styles["DQSubsection"]
        ))

        redundancy_columns = [
            "Class",
            "Total_Images",
            "Near_Duplicate_Pairs",
            "Unique_Images_Involved",
            "Near_Duplicate_Image_Percentage"
        ]

        story.append(self._make_table(
            self._select_columns(
                redundancy_classwise,
                redundancy_columns
            )
        ))

        story.extend(self._add_plot(
            "classwise_redundancy.png",
            "Figure 6. Class-wise near-duplicate percentage"
        ))

        # ==================================================
        # 9. INTEGRITY
        # ==================================================

        

        story.append(Paragraph(
            "6. Dataset Integrity",
            self.styles["DQSection"]
        ))

        story.append(Paragraph(
            "Integrity checks assess whether image files are "
            "readable and structurally valid. These checks do not "
            "establish whether image labels are correct.",
            self.styles["DQBody"]
        ))

        story.append(self._make_table(integrity_summary))

        story.append(Paragraph(
            "Class-wise Integrity",
            self.styles["DQSubsection"]
        ))

        integrity_columns = [
            "Class",
            "Total_Images",
            "Valid_Images",
            "Corrupt_Images",
            "Invalid_Dimensions",
            "Extension_Mismatches",
            "Integrity_Issue_Percentage"
        ]

        story.append(self._make_table(
            self._select_columns(
                integrity_classwise,
                integrity_columns
            )
        ))

        story.extend(self._add_plot(
            "integrity_assessment.png",
            "Figure 7. Dataset integrity assessment"
        ))

        # ==================================================
        # 10. OUTLIER ANALYSIS
        # ==================================================

        

        story.append(Paragraph(
            "7. Statistical Outlier Analysis",
            self.styles["DQSection"]
        ))

        story.append(Paragraph(
            "IQR and robust Z-score methods identify images "
            "with unusual statistical characteristics. Flagged "
            "images should be inspected rather than automatically "
            "removed.",
            self.styles["DQBody"]
        ))

        outlier_columns = [
            "Class",
            "Total_Images",
            "IQR_Outliers",
            "RobustZ_Outliers",
            "Any_Outliers",
            "Outlier_Percentage"
        ]

        story.append(self._make_table(
            self._select_columns(
                outlier_classwise,
                outlier_columns
            )
        ))

        story.extend(self._add_plot(
            "classwise_outliers.png",
            "Figure 8. Class-wise statistical outliers"
        ))

        story.append(Paragraph(
            "Metric-wise Outlier Analysis",
            self.styles["DQSubsection"]
        ))

        story.append(self._make_table(outlier_metricwise))

        story.extend(self._add_plot(
            "outlier_metric_comparison.png",
            "Figure 9. Metric-wise outlier comparison"
        ))

        # ==================================================
        # 11. CONCLUSIONS AND LIMITATIONS
        # ==================================================

        

        story.append(Paragraph(
            "8. Conclusions and Limitations",
            self.styles["DQSection"]
        ))

        story.append(Paragraph(
            "The DQVision assessment provides complementary "
            "indicators of image dataset quality. Class distribution "
            "describes representation, image properties describe "
            "technical characteristics, pixel statistics describe "
            "intensity distributions, redundancy analysis identifies "
            "repeated content, integrity checks evaluate file "
            "validity, and outlier analysis highlights unusual "
            "samples.",
            self.styles["DQBody"]
        ))

        story.append(Paragraph(
            "Interpretation Guidelines",
            self.styles["DQSubsection"]
        ))

        guidelines = [
            "Class imbalance should be considered when selecting "
            "evaluation metrics and designing data splits.",

            "Low pixel-level diversity does not necessarily indicate "
            "low semantic or morphological diversity.",

            "Perceptual-hash matches are candidates for verification, "
            "not automatic proof of duplicate content.",

            "Statistical outliers are not necessarily erroneous "
            "images.",

            "A clean integrity report does not guarantee the absence "
            "of label errors, data leakage, or acquisition bias.",

            "Embedding-free analysis cannot fully characterize "
            "semantic diversity or class separability."
        ]

        for item in guidelines:
            story.append(Paragraph(
                "• " + item,
                self.styles["DQBody"]
            ))

        story.append(Paragraph(
            "Limitations",
            self.styles["DQSubsection"]
        ))

        story.append(Paragraph(
            "This report presents embedding-free dataset quality "
            "indicators. It does not establish model performance, "
            "generalization ability, label correctness, or the "
            "absence of data leakage. These require additional "
            "validation experiments and, where appropriate, "
            "embedding-based or domain-specific analysis.",
            self.styles["DQBody"]
        ))

        story.append(Spacer(1, 10 * mm))

        story.append(Paragraph(
            "End of Report",
            ParagraphStyle(
                "DQEnd",
                parent=self.styles["DQSubtitle"],
                fontName="Helvetica-Bold",
                fontSize=12,
                textColor=colors.HexColor("#183153")
            )
        ))

        # ==================================================
        # BUILD PDF
        # ==================================================

        output_path = os.path.join(
            self.output_dir,
            self.report_name
        )

        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=20 * mm,
            leftMargin=20 * mm,
            topMargin=21 * mm,
            bottomMargin=19 * mm,
            title="DQVision Professional Dataset Quality Report",
            author="DQVision"
        )

        doc.build(
            story,
            onFirstPage=self._page_decor,
            onLaterPages=self._page_decor
        )

        size_kb = os.path.getsize(output_path) / 1024

        print("\n" + "=" * 60)
        print("DQVision PROFESSIONAL PDF REPORT")
        print("=" * 60)
        print("Status: Successfully generated")
        print("File:", output_path)
        print(f"Size: {size_kb:.2f} KB")
        print("=" * 60)

        return output_path
