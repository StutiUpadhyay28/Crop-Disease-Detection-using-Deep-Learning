"""
Download the PlantVillage dataset.

PlantVillage is the standard benchmark for this task: ~54,000 labelled leaf
images across 38 classes (14 crop species x healthy/diseased states).

------------------------------------------------------------------------------
Option A — Kaggle CLI (recommended)
------------------------------------------------------------------------------
1. pip install kaggle
2. Create an API token: kaggle.com -> Account -> "Create New API Token".
   Place the downloaded kaggle.json at ~/.kaggle/kaggle.json
   (chmod 600 ~/.kaggle/kaggle.json on Linux/Mac).
3. python download_data.py

This downloads and extracts into data/PlantVillage/<ClassName>/*.jpg, which is
exactly the layout data_loader.py expects.

------------------------------------------------------------------------------
Option B — TensorFlow Datasets (no Kaggle account)
------------------------------------------------------------------------------
    import tensorflow_datasets as tfds
    ds, info = tfds.load("plant_village", as_supervised=True, with_info=True)

Note: TFDS returns in-memory tf.data datasets rather than a folder of files, so
you'd adapt data_loader.py to consume them directly instead of reading paths.
------------------------------------------------------------------------------
"""

import subprocess
import sys
import zipfile
from pathlib import Path

import config

# A widely-mirrored PlantVillage upload. Swap for any equivalent Kaggle dataset
# if this slug ever changes.
KAGGLE_DATASET = "abdallahalidev/plantvillage-dataset"


def download_with_kaggle():
    target = config.DATA_DIR.parent
    target.mkdir(parents=True, exist_ok=True)

    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("The 'kaggle' package is not installed. Run: pip install kaggle")
        sys.exit(1)

    print(f"Downloading {KAGGLE_DATASET} into {target} ...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(target)],
        check=True,
    )

    zips = list(target.glob("*.zip"))
    for z in zips:
        print(f"Extracting {z.name} ...")
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(target)
        z.unlink()

    print("\nDone. If images landed in a nested folder, move them so the layout is:")
    print(f"  {config.DATA_DIR}/<ClassName>/<image>.jpg")
    print("Then verify with:  python data_loader.py")


if __name__ == "__main__":
    download_with_kaggle()
