from pathlib import Path
import csv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

def load_split_samples(split_dir: Path):
    split_dir = Path(split_dir)
    csv_path = split_dir / "labels.csv"
    samples = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = split_dir / "images" / row["image_name"]
            x = float(row["x_norm"])
            y = float(row["y_norm"])
            samples.append((img_path, np.array([x, y], dtype=np.float32)))
    return samples

def make_batch(samples, size=(224, 224)):
    w, h = size
    imgs, targets = [], []
    for img_path, target in samples:
        img = Image.open(img_path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0          # (H, W, 3)
        arr = np.transpose(arr, (2, 0, 1))                        # (3, H, W)
        imgs.append(arr)
        targets.append(target)
    return np.stack(imgs, axis=0), np.stack(targets, axis=0)

if __name__ == "__main__":
    root = Path("dummy_data")
    for split in ("train", "val", "test"):
        samples = load_split_samples(root / split)
        batch_imgs, batch_targets = make_batch(samples[:4])
        has_nan = np.isnan(batch_imgs).any() or np.isnan(batch_targets).any()
        print(
            f"[{split}] n={len(samples)} | "
            f"imgs={batch_imgs.shape} ({batch_imgs.min():.3f}..{batch_imgs.max():.3f}) | "
            f"targets={batch_targets.shape} ({batch_targets.min():.3f}..{batch_targets.max():.3f}) | "
            f"nan={has_nan}"
        )
class FootDataset(Dataset):
    def __init__(self, split_dir: Path, labels_csv: Path | None = None, img_size: int = 224):
        self.split_dir = Path(split_dir)
        self.img_size = int(img_size)
        self.samples = load_split_samples(self.split_dir)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, target = self.samples[idx]
        img = Image.open(img_path).convert("RGB").resize(
            (self.img_size, self.img_size), Image.Resampling.BILINEAR
        )
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))  # (3, H, W) trong [0, 1]
        return torch.from_numpy(arr), torch.from_numpy(target.astype(np.float32))