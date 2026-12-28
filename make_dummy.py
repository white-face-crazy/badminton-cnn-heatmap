from pathlib import Path
import csv
import numpy as np
from PIL import Image

ROOT = Path("dummy_data")
SPLITS = {"train": 16, "val": 8, "test": 8}
W, H = 224, 224
rng = np.random.default_rng(42)

for split, n in SPLITS.items():
    img_dir = ROOT / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        arr = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
        name = f"{split}_{i:03d}.png"
        Image.fromarray(arr).save(img_dir / name)
        x_norm = float(rng.uniform(0.1, 0.9))
        y_norm = float(rng.uniform(0.1, 0.9))
        rows.append((name, f"{x_norm:.4f}", f"{y_norm:.4f}"))
    with (ROOT / split / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "x_norm", "y_norm"])
        writer.writerows(rows)
print("Done dummy_data")
