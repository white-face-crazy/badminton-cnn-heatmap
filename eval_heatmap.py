from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import FootDataset
from model import BadmintonFootCNN, load_config, normalize_batch


def classify_zone(x_norm: float, y_norm: float) -> str:
    """Chia sân thành 3 vùng dọc (lưới/giữa/cuối) x 3 vùng ngang (trái/giữa/phải)."""
    if y_norm < 1.0 / 3.0:
        depth = "net"
    elif y_norm < 2.0 / 3.0:
        depth = "mid"
    else:
        depth = "back"

    if x_norm < 1.0 / 3.0:
        side = "left"
    elif x_norm < 2.0 / 3.0:
        side = "center"
    else:
        side = "right"
    return f"{depth}_{side}"


def load_checkpoint(ckpt_path: Path, cfg: dict[str, Any], device: torch.device) -> BadmintonFootCNN:
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_cfg = ckpt.get("config", cfg)
    model = BadmintonFootCNN(
        backbone_name=str(ckpt_cfg.get("backbone", cfg.get("backbone", "resnet18"))),
        pretrained=False,
        dropout=float(ckpt_cfg.get("dropout", cfg.get("dropout", 0.2))),
    ).to(device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model


def save_heatmap_png(heatmap: np.ndarray, out_path: Path) -> None:
    """Chuẩn hóa ma trận 0..max về ảnh xám/nhiệt đơn giản bằng Pillow (không cần thêm thư viện)."""
    max_val = float(heatmap.max())
    norm = heatmap / max_val if max_val > 0 else heatmap
    img_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(img_u8, mode="L").save(out_path)


def evaluate_test_zones(
    model: BadmintonFootCNN,
    data_root: Path,
    cfg: dict[str, Any],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    test_dir = data_root / "test"
    labels_csv = test_dir / "labels.csv"
    ds = FootDataset(split_dir=test_dir, labels_csv=labels_csv, img_size=int(cfg["img_size"]))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    court_w, court_h = cfg.get("court_size", [610, 1340])
    scale = np.array([court_w, court_h], dtype=np.float32)

    all_errors_norm: list[float] = []
    all_errors_court: list[float] = []
    zone_errors: dict[str, list[float]] = {}

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            if imgs.min() >= 0.0 and imgs.max() <= 1.0:
                imgs = normalize_batch(imgs, cfg)
            preds = model(imgs).cpu().numpy()
            gts = targets.numpy()

            diff_norm = preds - gts
            err_norm = np.linalg.norm(diff_norm, axis=-1)
            err_court = np.linalg.norm(diff_norm * scale, axis=-1)

            for p_xy, g_xy, e_n, e_c in zip(preds, gts, err_norm, err_court):
                all_errors_norm.append(float(e_n))
                all_errors_court.append(float(e_c))
                zone = classify_zone(float(g_xy[0]), float(g_xy[1]))
                zone_errors.setdefault(zone, []).append(float(e_c))

    zone_summary = {
        zone: {
            "count": len(vals),
            "mean_error_court": float(np.mean(vals)),
        }
        for zone, vals in sorted(zone_errors.items())
    }

    return {
        "samples": len(all_errors_norm),
        "mean_epe_norm": float(np.mean(all_errors_norm)) if all_errors_norm else 0.0,
        "mean_epe_court": float(np.mean(all_errors_court)) if all_errors_court else 0.0,
        "zones": zone_summary,
    }


def accumulate_window_heatmap(
    model: BadmintonFootCNN,
    data_root: Path,
    split: str,
    cfg: dict[str, Any],
    device: torch.device,
    fps: float,
    minutes: float,
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    """Cộng dồn tọa độ dự đoán trong cửa sổ `minutes` phút vào ma trận 0 (grid_h x grid_w)."""
    split_dir = data_root / split
    ds = FootDataset(split_dir=split_dir, labels_csv=split_dir / "labels.csv", img_size=int(cfg["img_size"]))
    max_frames = min(len(ds), int(round(fps * 60.0 * minutes)))

    heatmap = np.zeros((grid_h, grid_w), dtype=np.float32)
    batch_imgs: list[torch.Tensor] = []

    def flush_batch() -> None:
        if not batch_imgs:
            return
        batch = torch.stack(batch_imgs, dim=0).to(device)
        coords = model.predict_court_coords(batch, cfg, (grid_h, grid_w)).cpu().numpy()
        for cx, cy in coords:
            col = int(np.clip(round(float(cx)), 0, grid_w - 1))
            row = int(np.clip(round(float(cy)), 0, grid_h - 1))
            heatmap[row, col] += 1.0
        batch_imgs.clear()

    for idx in range(max_frames):
        img, _ = ds[idx]
        batch_imgs.append(img)
        if len(batch_imgs) == 32:
            flush_batch()
    flush_batch()
    return heatmap


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đánh giá test theo vùng sân và tạo heatmap 10 phút")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("config.json"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs_eval"))
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--grid-h", type=int, default=64)
    p.add_argument("--grid-w", type=int, default=32)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(args.checkpoint, cfg, device)

    zone_report = evaluate_test_zones(
        model=model,
        data_root=args.data_root,
        cfg=cfg,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    (args.output_dir / "zone_errors.json").write_text(json.dumps(zone_report, indent=2), encoding="utf-8")

    heatmap = accumulate_window_heatmap(
        model=model,
        data_root=args.data_root,
        split=args.split,
        cfg=cfg,
        device=device,
        fps=args.fps,
        minutes=args.minutes,
        grid_h=args.grid_h,
        grid_w=args.grid_w,
    )
    np.save(args.output_dir / "heatmap_10min.npy", heatmap)
    save_heatmap_png(heatmap, args.output_dir / "heatmap_10min.png")
    print(f"Saved zone_errors.json & heatmap_10min.* to {args.output_dir}")


if __name__ == "__main__":
    main()
