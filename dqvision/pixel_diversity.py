
import os
import numpy as np
import pandas as pd

from PIL import Image
from tqdm.auto import tqdm
from scipy.spatial.distance import jensenshannon
from itertools import combinations


class PixelDiversity:

    def __init__(
        self,
        dataset_path,
        bins=64,
        max_pairs=50000,
        random_state=42
    ):

        self.dataset_path = dataset_path
        self.bins = bins
        self.max_pairs = max_pairs
        self.random_state = random_state

        self.extensions = (
            ".jpg", ".jpeg", ".png",
            ".bmp", ".tif", ".tiff", ".webp"
        )

        self.histograms = {}
        self.image_metrics = []

    # --------------------------------------------------
    # 1. Extract image histograms and pixel statistics
    # --------------------------------------------------

    def extract_histograms(self):

        self.histograms = {}
        self.image_metrics = []

        for cls in sorted(os.listdir(self.dataset_path)):

            folder = os.path.join(self.dataset_path, cls)

            if not os.path.isdir(folder):
                continue

            files = [
                f for f in os.listdir(folder)
                if f.lower().endswith(self.extensions)
                and os.path.isfile(os.path.join(folder, f))
            ]

            self.histograms[cls] = []

            for filename in tqdm(files, desc=f"Processing {cls}"):

                path = os.path.join(folder, filename)

                try:

                    with Image.open(path) as img:

                        arr = np.asarray(
                            img.convert("L"),
                            dtype=np.uint8
                        )

                    hist, _ = np.histogram(
                        arr,
                        bins=self.bins,
                        range=(0, 256)
                    )

                    hist = hist.astype(float)
                    hist /= hist.sum()

                    nonzero = hist[hist > 0]

                    entropy = -np.sum(
                        nonzero * np.log2(nonzero)
                    )

                    self.histograms[cls].append(hist)

                    self.image_metrics.append({

                        "Class": cls,
                        "Filename": filename,
                        "Intensity_Mean": arr.mean(),
                        "Intensity_Variance": arr.var(),
                        "Intensity_Std": arr.std(),
                        "Histogram_Entropy": entropy

                    })

                except Exception as e:

                    print(f"Error processing {path}: {e}")

        self.image_metrics = pd.DataFrame(
            self.image_metrics
        )

        return self.histograms

    # --------------------------------------------------
    # 2. Efficient intra-class diversity
    # --------------------------------------------------

    def intra_class_diversity(self):

        rng = np.random.default_rng(self.random_state)

        results = []

        for cls, hists in self.histograms.items():

            hists = np.asarray(hists, dtype=np.float64)

            n = len(hists)

            total_pairs = n * (n - 1) // 2

            if total_pairs == 0:

                results.append({
                    "Class": cls,
                    "Images": n,
                    "Total_Possible_Pairs": total_pairs,
                    "Pairs_Sampled": 0,
                    "Mean_Intra_Class_JS_Distance": np.nan,
                    "Std_Intra_Class_JS_Distance": np.nan
                })

                continue

            # Exact computation for small classes
            if total_pairs <= self.max_pairs:

                pair_indices = list(combinations(range(n), 2))

            else:

                # Random sampling of unique image pairs
                pair_set = set()

                while len(pair_set) < self.max_pairs:

                    i = rng.integers(0, n, size=self.max_pairs)
                    j = rng.integers(0, n, size=self.max_pairs)

                    valid = i != j

                    pairs = zip(
                        np.minimum(i[valid], j[valid]),
                        np.maximum(i[valid], j[valid])
                    )

                    pair_set.update(pairs)

                pair_indices = list(pair_set)[:self.max_pairs]

            # Calculate sampled pairwise distances
            distances = np.array([
                jensenshannon(hists[i], hists[j])
                for i, j in pair_indices
            ])

            results.append({

                "Class": cls,
                "Images": n,
                "Total_Possible_Pairs": total_pairs,
                "Pairs_Sampled": len(distances),
                "Mean_Intra_Class_JS_Distance": distances.mean(),
                "Std_Intra_Class_JS_Distance": distances.std()

            })

        return pd.DataFrame(results)

    # --------------------------------------------------
    # 3. Inter-class diversity
    # --------------------------------------------------

    def inter_class_diversity(self):

        results = []

        classes = list(self.histograms.keys())

        for c1, c2 in combinations(classes, 2):

            h1 = np.mean(self.histograms[c1], axis=0)
            h2 = np.mean(self.histograms[c2], axis=0)

            distance = jensenshannon(h1, h2)

            results.append({

                "Class_1": c1,
                "Class_2": c2,
                "JS_Distance": distance

            })

        return pd.DataFrame(results)

    # --------------------------------------------------
    # 4. Summary
    # --------------------------------------------------

    def summary(self):

        if not self.histograms:
            raise RuntimeError(
                "Run extract_histograms() first."
            )

        print("\nPIXEL DIVERSITY SUMMARY")
        print("=" * 75)

        print("\nClass-wise intra-class diversity:")

        print(
            self.intra_class_diversity()
            .round(5)
            .to_string(index=False)
        )

        print("\nInter-class histogram diversity:")

        print(
            self.inter_class_diversity()
            .round(5)
            .to_string(index=False)
        )

        print("\nImage-level intensity statistics:")

        print(
            self.image_metrics.groupby("Class")[
                [
                    "Intensity_Mean",
                    "Intensity_Variance",
                    "Intensity_Std",
                    "Histogram_Entropy"
                ]
            ].mean().round(4)
        )
