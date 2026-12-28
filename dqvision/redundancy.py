
import os
import hashlib
import imagehash
import pandas as pd

from PIL import Image
from tqdm.auto import tqdm
from collections import defaultdict


class BKTree:
    """BK-tree for efficient Hamming-distance searches."""

    def __init__(self):
        self.tree = None

    @staticmethod
    def distance(a, b):
        return (a ^ b).bit_count()

    def add(self, value, index):

        if self.tree is None:
            self.tree = [value, [index], {}]
            return

        node = self.tree

        while True:

            dist = self.distance(value, node[0])

            if dist == 0:
                node[1].append(index)
                return

            if dist not in node[2]:
                node[2][dist] = [value, [index], {}]
                return

            node = node[2][dist]

    def search(self, value, threshold):

        results = []

        if self.tree is None:
            return results

        stack = [self.tree]

        while stack:

            node = stack.pop()
            dist = self.distance(value, node[0])

            if dist <= threshold:
                results.extend(
                    [(idx, dist) for idx in node[1]]
                )

            lower = dist - threshold
            upper = dist + threshold

            for edge, child in node[2].items():

                if lower <= edge <= upper:
                    stack.append(child)

        return results


class RedundancyAnalyzer:
    """
    Dataset redundancy assessment using:

    1. SHA-256 exact duplicate detection
    2. Perceptual hashing (pHash)
    3. BK-tree near-duplicate search
    4. Class-wise redundancy statistics
    5. Cross-class candidate identification
    6. CSV report generation
    """

    IMAGE_EXTENSIONS = (
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff", ".webp"
    )

    def __init__(
        self,
        dataset_path,
        hash_size=8,
        threshold=5,
        random_state=42
    ):

        self.dataset_path = dataset_path
        self.hash_size = hash_size
        self.threshold = threshold
        self.random_state = random_state

        self.results = None
        self.exact_duplicates = None
        self.near_duplicates = None
        self.class_summary = None
        self.cross_class_candidates = None

    # --------------------------------------------------
    # 1. Collect dataset images
    # --------------------------------------------------

    def _get_image_files(self):

        image_files = []

        for class_name in sorted(os.listdir(self.dataset_path)):

            class_path = os.path.join(
                self.dataset_path, class_name
            )

            if not os.path.isdir(class_path):
                continue

            for filename in sorted(os.listdir(class_path)):

                if filename.lower().endswith(
                    self.IMAGE_EXTENSIONS
                ):

                    image_files.append({
                        "Class": class_name,
                        "Filename": filename,
                        "Path": os.path.join(
                            class_path, filename
                        )
                    })

        return image_files

    # --------------------------------------------------
    # 2. Exact duplicate hashing
    # --------------------------------------------------

    @staticmethod
    def _calculate_sha256(filepath):

        sha256 = hashlib.sha256()

        with open(filepath, "rb") as f:

            for chunk in iter(
                lambda: f.read(8192), b""
            ):
                sha256.update(chunk)

        return sha256.hexdigest()

    # --------------------------------------------------
    # 3. Extract SHA-256 and pHash
    # --------------------------------------------------

    def analyze(self):

        image_files = self._get_image_files()
        records = []

        for item in tqdm(
            image_files,
            desc="Calculating image hashes"
        ):

            filepath = item["Path"]

            try:

                sha256 = self._calculate_sha256(filepath)

                with Image.open(filepath) as img:

                    phash = imagehash.phash(
                        img.convert("RGB"),
                        hash_size=self.hash_size
                    )

                records.append({
                    "Class": item["Class"],
                    "Filename": item["Filename"],
                    "Path": filepath,
                    "SHA256": sha256,
                    "pHash": str(phash)
                })

            except Exception as e:

                print(f"Error processing {filepath}: {e}")

        self.results = pd.DataFrame(records)

        # Reset dependent results when re-analyzing
        self.exact_duplicates = None
        self.near_duplicates = None
        self.class_summary = None
        self.cross_class_candidates = None

        return self.results

    # --------------------------------------------------
    # 4. Exact duplicate groups
    # --------------------------------------------------

    def find_exact_duplicates(self):

        if self.results is None:
            self.analyze()

        duplicates = []

        for sha256, group in self.results.groupby("SHA256"):

            if len(group) > 1:

                duplicates.append({
                    "SHA256": sha256,
                    "Number_of_Images": len(group),
                    "Number_of_Classes": group["Class"].nunique(),
                    "Classes": ", ".join(
                        sorted(group["Class"].unique())
                    ),
                    "Files": " | ".join(group["Path"].tolist())
                })

        self.exact_duplicates = pd.DataFrame(
            duplicates,
            columns=[
                "SHA256",
                "Number_of_Images",
                "Number_of_Classes",
                "Classes",
                "Files"
            ]
        )

        return self.exact_duplicates

    # --------------------------------------------------
    # 5. Near-duplicate detection using BK-tree
    # --------------------------------------------------

    def find_near_duplicates(self, threshold=None):

        if self.results is None:
            self.analyze()

        if threshold is None:
            threshold = self.threshold

        df = self.results.reset_index(drop=True)

        hashes = [
            int(value, 16)
            for value in df["pHash"]
        ]

        tree = BKTree()

        for i, value in enumerate(
            tqdm(hashes, desc="Building BK-tree")
        ):
            tree.add(value, i)

        records = []

        for i, value in enumerate(
            tqdm(hashes, desc="Searching near-duplicates")
        ):

            matches = tree.search(value, threshold)

            for j, distance in matches:

                if j <= i:
                    continue

                records.append({
                    "File_1": df.iloc[i]["Path"],
                    "Class_1": df.iloc[i]["Class"],
                    "File_2": df.iloc[j]["Path"],
                    "Class_2": df.iloc[j]["Class"],
                    "Hamming_Distance": distance
                })

        self.near_duplicates = pd.DataFrame(
            records,
            columns=[
                "File_1",
                "Class_1",
                "File_2",
                "Class_2",
                "Hamming_Distance"
            ]
        )

        self.cross_class_candidates = (
            self.near_duplicates[
                self.near_duplicates["Class_1"]
                != self.near_duplicates["Class_2"]
            ].copy()
        )

        return self.near_duplicates

    # --------------------------------------------------
    # 6. Class-wise redundancy statistics
    # --------------------------------------------------

    def calculate_class_statistics(self):

        if self.results is None:
            self.analyze()

        if self.near_duplicates is None:
            self.find_near_duplicates()

        records = []

        for class_name, group in self.results.groupby("Class"):

            class_pairs = self.near_duplicates[
                (self.near_duplicates["Class_1"] == class_name)
                & (self.near_duplicates["Class_2"] == class_name)
            ]

            involved_files = set(
                class_pairs["File_1"].tolist()
                + class_pairs["File_2"].tolist()
            )

            image_count = len(group)

            records.append({
                "Class": class_name,
                "Total_Images": image_count,
                "Near_Duplicate_Pairs": len(class_pairs),
                "Zero_Distance_Pairs": int(
                    (class_pairs["Hamming_Distance"] == 0).sum()
                ),
                "Unique_Images_Involved": len(involved_files),
                "Near_Duplicate_Image_Percentage": (
                    len(involved_files) / image_count * 100
                    if image_count else 0
                ),
                "Mean_Hamming_Distance": (
                    class_pairs["Hamming_Distance"].mean()
                    if len(class_pairs) else float("nan")
                )
            })

        self.class_summary = pd.DataFrame(records)

        return self.class_summary

    # --------------------------------------------------
    # 7. Overall redundancy summary
    # --------------------------------------------------

    def get_summary(self):

        if self.results is None:
            self.analyze()

        if self.exact_duplicates is None:
            self.find_exact_duplicates()

        if self.near_duplicates is None:
            self.find_near_duplicates()

        if self.class_summary is None:
            self.calculate_class_statistics()

        total_images = len(self.results)

        exact_groups = len(self.exact_duplicates)

        exact_involved = (
            int(self.exact_duplicates["Number_of_Images"].sum())
            if exact_groups else 0
        )

        exact_excess = (
            int(
                (
                    self.exact_duplicates["Number_of_Images"] - 1
                ).sum()
            )
            if exact_groups else 0
        )

        unique_near_files = set(
            self.near_duplicates["File_1"].tolist()
            + self.near_duplicates["File_2"].tolist()
        )

        cross_pairs = len(self.cross_class_candidates)

        summary = {
            "Total_Images": total_images,
            "Exact_Duplicate_Groups": exact_groups,
            "Exact_Duplicate_Images_Involved": exact_involved,
            "Exact_Duplicate_Image_Percentage": (
                exact_involved / total_images * 100
                if total_images else 0
            ),
            "Excess_Exact_Copies": exact_excess,
            "Near_Duplicate_Pairs": len(self.near_duplicates),
            "Unique_Images_In_Near_Duplicate_Pairs": len(
                unique_near_files
            ),
            "Near_Duplicate_Image_Percentage": (
                len(unique_near_files) / total_images * 100
                if total_images else 0
            ),
            "Cross_Class_Exact_Duplicate_Groups": int(
                (
                    self.exact_duplicates["Number_of_Classes"] > 1
                ).sum()
            ) if exact_groups else 0,
            "Cross_Class_Near_Duplicate_Pairs": cross_pairs,
            "pHash_Threshold": self.threshold
        }

        return pd.DataFrame(
            list(summary.items()),
            columns=["Metric", "Value"]
        )

    # --------------------------------------------------
    # 8. Print complete report
    # --------------------------------------------------

    def summary(self):

        overall = self.get_summary()

        print("\nDQVision REDUNDANCY ANALYSIS")
        print("=" * 75)

        print("\nOverall statistics:")
        print(overall.to_string(index=False))

        print("\nClass-wise near-duplicate statistics:")
        print(self.class_summary.to_string(index=False))

        print("\nCross-class near-duplicate candidates:")
        if len(self.cross_class_candidates):
            print(
                self.cross_class_candidates[
                    [
                        "Class_1",
                        "Class_2",
                        "Hamming_Distance"
                    ]
                ].to_string(index=False)
            )
        else:
            print("None detected.")

        print("\nNote: Near-duplicate candidates require verification.")

    # --------------------------------------------------
    # 9. Export reports
    # --------------------------------------------------

    def export_reports(self, output_dir=None):

        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(self.dataset_path),
                "DQVision",
                "output",
                "reports"
            )

        os.makedirs(output_dir, exist_ok=True)

        if self.results is None:
            self.analyze()

        if self.exact_duplicates is None:
            self.find_exact_duplicates()

        if self.near_duplicates is None:
            self.find_near_duplicates()

        if self.class_summary is None:
            self.calculate_class_statistics()

        overall = self.get_summary()

        reports = {
            "redundancy_summary.csv": overall,
            "exact_duplicate_groups.csv": self.exact_duplicates,
            "near_duplicate_pairs.csv": self.near_duplicates,
            "classwise_redundancy.csv": self.class_summary,
            "cross_class_candidates.csv": self.cross_class_candidates
        }

        for filename, dataframe in reports.items():

            filepath = os.path.join(output_dir, filename)

            dataframe.to_csv(filepath, index=False)

            print(f"Saved: {filepath}")

        return output_dir
