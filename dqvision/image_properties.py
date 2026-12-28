
import os
import numpy as np
import pandas as pd

from PIL import Image
from tqdm.auto import tqdm


class ImageProperties:

    def __init__(self, dataset_path):

        self.dataset_path = dataset_path

        self.extensions = (
            ".jpg", ".jpeg", ".png",
            ".bmp", ".tif", ".tiff", ".webp"
        )

    def analyze(self):

        records = []

        for cls in sorted(os.listdir(self.dataset_path)):

            folder = os.path.join(self.dataset_path, cls)

            if not os.path.isdir(folder):
                continue

            files = [
                f for f in os.listdir(folder)
                if f.lower().endswith(self.extensions)
            ]

            for filename in tqdm(
                files,
                desc=f"Analyzing {cls}"
            ):

                path = os.path.join(folder, filename)

                try:
                    with Image.open(path) as img:

                        width, height = img.size
                        mode = img.mode

                        arr = np.asarray(
                            img.convert("L"),
                            dtype=np.float32
                        )

                        records.append({

                            "Class": cls,
                            "Filename": filename,
                            "Width": width,
                            "Height": height,
                            "Resolution": width * height,
                            "Aspect_Ratio": width / height,
                            "File_Size_KB": os.path.getsize(path) / 1024,
                            "Color_Mode": mode,
                            "Pixel_Mean": arr.mean(),
                            "Pixel_Std": arr.std(),
                            "Pixel_Min": arr.min(),
                            "Pixel_Max": arr.max()

                        })

                except Exception as e:

                    print(f"Error reading {path}: {e}")

        self.results = pd.DataFrame(records)

        return self.results

    def summary(self):

        if not hasattr(self, "results"):
            raise RuntimeError("Run analyze() first.")

        print("\nIMAGE CHARACTERISTICS SUMMARY")
        print("=" * 60)

        print("\nImage count:", len(self.results))

        print("\nColor mode distribution:")
        print(self.results["Color_Mode"].value_counts())

        print("\nNumerical characteristics:")
        print(
            self.results.select_dtypes(
                include=np.number
            ).describe().round(3)
        )

        print("\nClass-wise image dimensions:")
        print(
            self.results.groupby("Class")[
                ["Width", "Height", "Resolution"]
            ].agg(["min", "max", "mean"]).round(2)
        )
