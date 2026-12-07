"""Check the environment: Python, TensorFlow, and whether the dataset can be read."""
import sys
from pathlib import Path

import tensorflow as tf

print("Python     :", sys.version.split()[0])
print("TensorFlow :", tf.__version__)
print("GPU        :", tf.config.list_physical_devices("GPU") or "none (using CPU)")

# Path is relative to the repository root
root = Path("data/Classification")
if not root.exists():
    sys.exit(f"Not found: {root.resolve()} - check where the dataset was unzipped")

# Count images per split and per class
for split in ["train", "val", "test"]:
    counts = {}
    for cls in ["Target_Absent", "Target_Present"]:
        files = [f for f in (root / split / cls).iterdir()
                 if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        counts[cls] = len(files)
    print(f"{split:5s}: {counts}")