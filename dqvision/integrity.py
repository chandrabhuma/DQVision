
import os
import pandas as pd

from PIL import Image, UnidentifiedImageError
from collections import defaultdict
from tqdm.auto import tqdm


class IntegrityAnalyzer:
    """
    Dataset integrity assessment.

    Checks:
    1. Zero-byte files
    2. Corrupt or unreadable images
    3. Invalid image dimensions
    4. Unexpected image formats
    5. File extension and actual format mismatch
    6. Duplicate filenames across classes
    7. Image metadata availability

    Note:
    Missing EXIF metadata is reported but is not automatically
    treated as an integrity error.
    """

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff", ".webp"
    }

    FORMAT_EXTENSIONS = {
        "JPEG": {".jpg", ".jpeg"},
        "PNG": {".png"},
        "BMP": {".bmp"},
        "TIFF": {".tif", ".tiff"},
        "WEBP": {".webp"}
    }

    def __init__(
        self,
        dataset_path,
        allowed_formats=None,
        min_width=1,
        min_height=1,
        expected_size=None
    ):

        self.dataset_path = dataset_path
        self.allowed_formats = (
            {fmt.upper() for fmt in allowed_formats}
            if allowed_formats is not None
            else set(self.FORMAT_EXTENSIONS.keys())
        )

        self.min_width = min_width
        self.min_height = min_height
        self.expected_size = expected_size

        self.results = None
        self.duplicate_filenames = None
        self.invalid_images = None
        self.summary_results = None

    # --------------------------------------------------
    # 1. Collect image files
    # --------------------------------------------------

    def _get_image_files(self):

        records = []

        for class_name in sorted(os.listdir(self.dataset_path)):

            class_path = os.path.join(
                self.dataset_path, class_name
            )

            if not os.path.isdir(class_path):
                continue

            for filename in sorted(os.listdir(class_path)):

                filepath = os.path.join(
                    class_path, filename
                )

                if (
                    os.path.isfile(filepath)
                    and filename.lower().endswith(
                        tuple(self.IMAGE_EXTENSIONS)
                    )
                ):

                    records.append({
                        "Class": class_name,
                        "Filename": filename,
                        "Path": filepath
                    })

        return records

    # --------------------------------------------------
    # 2. Inspect individual images
    # --------------------------------------------------

    def _inspect_image(self, item):

        filepath = item["Path"]
        filename = item["Filename"]

        record = {
            "Class": item["Class"],
            "Filename": filename,
            "Path": filepath,
            "File_Size_Bytes": 0,
            "File_Size_KB": 0.0,
            "Extension": os.path.splitext(filename)[1].lower(),
            "Actual_Format": None,
            "Width": None,
            "Height": None,
            "Color_Mode": None,
            "Has_EXIF": None,
            "Is_Zero_Byte": False,
            "Is_Readable": False,
            "Is_Corrupt": False,
            "Invalid_Dimensions": False,
            "Unexpected_Format": False,
            "Extension_Mismatch": False,
            "Status": "Unknown",
            "Error": None
        }

        try:

            file_size = os.path.getsize(filepath)

            record["File_Size_Bytes"] = file_size
            record["File_Size_KB"] = file_size / 1024

            # Check zero-byte files
            if file_size == 0:

                record["Is_Zero_Byte"] = True
                record["Is_Corrupt"] = True
                record["Status"] = "Zero-byte file"
                record["Error"] = "File size is zero"

                return record

            # Verify image structure
            with Image.open(filepath) as img:

                record["Actual_Format"] = img.format
                img.verify()

            # Reopen after verify and fully decode
            with Image.open(filepath) as img:

                img.load()

                width, height = img.size

                record["Width"] = width
                record["Height"] = height
                record["Color_Mode"] = img.mode
                record["Has_EXIF"] = bool(
                    img.getexif()
                )

            record["Is_Readable"] = True

            # Check dimensions
            if (
                width < self.min_width
                or height < self.min_height
            ):
                record["Invalid_Dimensions"] = True

            if self.expected_size is not None:

                if (width, height) != tuple(self.expected_size):
                    record["Invalid_Dimensions"] = True

            # Check actual format
            actual_format = record["Actual_Format"]

            if (
                actual_format is None
                or actual_format.upper() not in self.allowed_formats
            ):
                record["Unexpected_Format"] = True

            # Check extension against actual image format
            expected_extensions = self.FORMAT_EXTENSIONS.get(
                str(actual_format).upper(), set()
            )

            if record["Extension"] not in expected_extensions:
                record["Extension_Mismatch"] = True

            issues = []

            if record["Invalid_Dimensions"]:
                issues.append("Invalid dimensions")

            if record["Unexpected_Format"]:
                issues.append("Unexpected format")

            if record["Extension_Mismatch"]:
                issues.append("Extension mismatch")

            record["Status"] = (
                "; ".join(issues) if issues else "Valid"
            )

        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError
        ) as e:

            record["Is_Corrupt"] = True
            record["Status"] = "Corrupt or unreadable"
            record["Error"] = str(e)

        except Exception as e:

            record["Status"] = "Inspection error"
            record["Error"] = str(e)

        return record

    # --------------------------------------------------
    # 3. Run complete integrity analysis
    # --------------------------------------------------

    def analyze(self):

        image_files = self._get_image_files()

        records = []

        for item in tqdm(
            image_files,
            desc="Checking image integrity"
        ):

            records.append(
                self._inspect_image(item)
            )

        self.results = pd.DataFrame(records)

        # Reset dependent results
        self.duplicate_filenames = None
        self.invalid_images = None
        self.summary_results = None

        return self.results

    # --------------------------------------------------
    # 4. Detect duplicate filenames across classes
    # --------------------------------------------------

    def find_duplicate_filenames(self):

        if self.results is None:
            self.analyze()

        groups = self.results.groupby(
            self.results["Filename"].str.lower()
        )

        duplicates = []

        for filename, group in groups:

            if group["Class"].nunique() > 1:

                duplicates.append({
                    "Filename": filename,
                    "Number_of_Classes": group["Class"].nunique(),
                    "Classes": ", ".join(
                        sorted(group["Class"].unique())
                    ),
                    "Paths": " | ".join(group["Path"].tolist())
                })

        self.duplicate_filenames = pd.DataFrame(
            duplicates,
            columns=[
                "Filename",
                "Number_of_Classes",
                "Classes",
                "Paths"
            ]
        )

        return self.duplicate_filenames

    # --------------------------------------------------
    # 5. Collect invalid images
    # --------------------------------------------------

    def get_invalid_images(self):

        if self.results is None:
            self.analyze()

        issue_columns = [
            "Is_Corrupt",
            "Invalid_Dimensions",
            "Unexpected_Format",
            "Extension_Mismatch"
        ]

        invalid_mask = (
            self.results[issue_columns].fillna(False).any(axis=1)
            | (self.results["Status"] == "Inspection error")
        )

        self.invalid_images = self.results[
            invalid_mask
        ].copy()

        return self.invalid_images

    # --------------------------------------------------
    # 6. Generate overall summary
    # --------------------------------------------------

    def get_summary(self):

        if self.results is None:
            self.analyze()

        if self.duplicate_filenames is None:
            self.find_duplicate_filenames()

        df = self.results

        total = len(df)

        valid = int(
            (df["Status"] == "Valid").sum()
        )

        corrupt = int(df["Is_Corrupt"].sum())

        zero_byte = int(df["Is_Zero_Byte"].sum())

        invalid_dimensions = int(
            df["Invalid_Dimensions"].sum()
        )

        unexpected_formats = int(
            df["Unexpected_Format"].sum()
        )

        extension_mismatches = int(
            df["Extension_Mismatch"].sum()
        )

        readable = int(df["Is_Readable"].sum())

        metadata_available = int(
            df["Has_EXIF"].fillna(False).sum()
        )

        summary = {
            "Total_Images": total,
            "Readable_Images": readable,
            "Valid_Images": valid,
            "Corrupt_Images": corrupt,
            "Zero_Byte_Images": zero_byte,
            "Invalid_Dimensions": invalid_dimensions,
            "Unexpected_Formats": unexpected_formats,
            "Extension_Mismatches": extension_mismatches,
            "Duplicate_Filenames_Across_Classes": len(
                self.duplicate_filenames
            ),
            "Images_With_EXIF_Metadata": metadata_available,
            "Images_Without_EXIF_Metadata": total - metadata_available,
            "Integrity_Issue_Image_Percentage": (
                (total - valid) / total * 100
                if total else 0
            )
        }

        self.summary_results = pd.DataFrame(
            list(summary.items()),
            columns=["Metric", "Value"]
        )

        return self.summary_results

    # --------------------------------------------------
    # 7. Class-wise integrity statistics
    # --------------------------------------------------

    def class_statistics(self):

        if self.results is None:
            self.analyze()

        records = []

        for class_name, group in self.results.groupby("Class"):

            total = len(group)

            records.append({
                "Class": class_name,
                "Total_Images": total,
                "Valid_Images": int(
                    (group["Status"] == "Valid").sum()
                ),
                "Corrupt_Images": int(
                    group["Is_Corrupt"].sum()
                ),
                "Invalid_Dimensions": int(
                    group["Invalid_Dimensions"].sum()
                ),
                "Unexpected_Formats": int(
                    group["Unexpected_Format"].sum()
                ),
                "Extension_Mismatches": int(
                    group["Extension_Mismatch"].sum()
                ),
                "Integrity_Issue_Percentage": (
                    (
                        group["Status"] != "Valid"
                    ).sum() / total * 100
                    if total else 0
                )
            })

        return pd.DataFrame(records)

    # --------------------------------------------------
    # 8. Print integrity report
    # --------------------------------------------------

    def summary(self):

        overall = self.get_summary()
        classwise = self.class_statistics()

        print("\nDQVision DATASET INTEGRITY REPORT")
        print("=" * 75)

        print("\nOverall statistics:")
        print(overall.to_string(index=False))

        print("\nClass-wise integrity statistics:")
        print(classwise.to_string(index=False))

        print("\nInvalid images:")

        invalid = self.get_invalid_images()

        if len(invalid):
            print(
                invalid[
                    ["Class", "Filename", "Status", "Error"]
                ].to_string(index=False)
            )
        else:
            print("No invalid images detected.")

        print("\nDuplicate filenames across classes:")

        duplicates = self.find_duplicate_filenames()

        if len(duplicates):
            print(duplicates.to_string(index=False))
        else:
            print("No duplicate filenames across classes.")

    # --------------------------------------------------
    # 9. Export CSV reports
    # --------------------------------------------------

    def export_reports(self, output_dir):

        os.makedirs(output_dir, exist_ok=True)

        if self.results is None:
            self.analyze()

        if self.duplicate_filenames is None:
            self.find_duplicate_filenames()

        if self.invalid_images is None:
            self.get_invalid_images()

        overall = self.get_summary()
        classwise = self.class_statistics()

        reports = {
            "integrity_summary.csv": overall,
            "image_integrity_details.csv": self.results,
            "invalid_images.csv": self.invalid_images,
            "duplicate_filenames.csv": self.duplicate_filenames,
            "classwise_integrity.csv": classwise
        }

        for filename, dataframe in reports.items():

            filepath = os.path.join(
                output_dir, filename
            )

            dataframe.to_csv(filepath, index=False)

            print(f"Saved: {filepath}")

        return output_dir
