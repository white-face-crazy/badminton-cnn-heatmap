from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FootDataset  # đổi tên class nếu dataset.py của bạn đặt tên khác
from model import BadmintonFootCNN, load_config, normalize_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_coord_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    court_size: list[float] | tuple[float, float],
) -> tuple[float, float]:
    """
    Trả về:
    - epe_norm: sai số khoảng cách Euclidean trung bình trên [0, 1]
    - epe_court: sai số quy đổi theo đơn vị sân (ví dụ cm hoặc px theo court_size)
    """
    diff_norm = preds - targets
    epe_norm = torch.linalg.norm(diff_norm, dim=-1).mean().item()

    scale = torch.tensor(court_size, dtype=preds.dtype, device=preds.device).view(1, 2)
    epe_court = torch.linalg.norm((preds - targets) * scale, dim=-1).mean().item()
    return epe_norm, epe_court


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    cfg: dict[str, Any],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_samples = 0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, targets in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, dtype=torch.float32, non_blocking=True)

            # Đảm bảo ảnh chuẩn hóa khớp config.json
            if imgs.min() >= 0.0 and imgs.max() <= 1.0:
                imgs = normalize_batch(imgs, cfg)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            preds = model(imgs)
            loss = criterion(preds, targets)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("Phát hiện NaN/Inf trong loss — kiểm tra lại nhãn hoặc learning rate.")

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            batch_size = imgs.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_preds.append(preds.detach().cpu())
            all_targets.append(targets.detach().cpu())

    cat_preds = torch.cat(all_preds, dim=0)
    cat_targets = torch.cat(all_targets, dim=0)
    epe_norm, epe_court = compute_coord_metrics(cat_preds, cat_targets, cfg.get("court_size", [1.0, 1.0]))

    return {
        "loss": total_loss / max(total_samples, 1),
        "epe_norm": epe_norm,
        "epe_court": epe_court,
    }


def build_loaders(data_root: Path, cfg: dict[str, Any], batch_size: int, num_workers: int):
    img_size = int(cfg["img_size"])
    loaders: dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        split_dir = data_root / split
        labels_csv = split_dir / "labels.csv"
        if not labels_csv.exists():
            raise FileNotFoundError(f"Thiếu file nhãn cho split '{split}': {labels_csv}")

        ds = FootDataset(split_dir=split_dir, labels_csv=labels_csv, img_size=img_size)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
    return loaders["train"], loaders["val"], loaders["test"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện CNN dự đoán tọa độ bàn chân cầu lông")
    p.add_argument("--data-root", type=Path, required=True, help="Thư mục chứa 3 split: train/, val/, test/")
    p.add_argument("--config", type=Path, default=Path("config.json"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-test", action="store_true", help="Chạy đánh giá 1 lần trên test sau khi train xong")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = build_loaders(
        data_root=args.data_root,
        cfg=cfg,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = BadmintonFootCNN(
        backbone_name=str(cfg.get("backbone", "resnet18")),
        pretrained=bool(cfg.get("pretrained", True)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)

    criterion = nn.SmoothL1Loss(beta=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_val_epe = math.inf
    best_ckpt_path = args.output_dir / "best_model.pt"

    print(f"Device: {device} | Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | Test={len(test_loader.dataset)}")

    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(model, train_loader, criterion, cfg, device, optimizer=optimizer)
        val_stats = run_epoch(model, val_loader, criterion, cfg, device, optimizer=None)
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | lr={lr_now:.2e} | "
            f"train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} | "
            f"val_epe_norm={val_stats['epe_norm']:.4f} val_epe_court={val_stats['epe_court']:.2f}"
        )

        # Chỉ lưu DUY NHẤT 1 file best_model.pt theo val_epe_norm tốt nhất
        if val_stats["epe_norm"] < best_val_epe:
            best_val_epe = val_stats["epe_norm"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_epe_norm": best_val_epe,
                    "config": cfg,
                },
                best_ckpt_path,
            )

    # Lưu bản config chuẩn đi kèm best_model.pt để suy luận không bị lệch
    shutil.copy2(args.config, args.output_dir / "config.json")
    print(f"Hoàn tất. Best model lưu tại: {best_ckpt_path} (best_val_epe_norm={best_val_epe:.4f})")

    if args.eval_test and best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        test_stats = run_epoch(model, test_loader, criterion, cfg, device, optimizer=None)
        metrics_path = args.output_dir / "test_metrics.json"
        metrics_path.write_text(json.dumps(test_stats, indent=2), encoding="utf-8")
        print(
            f"[TEST] loss={test_stats['loss']:.4f} | "
            f"epe_norm={test_stats['epe_norm']:.4f} | epe_court={test_stats['epe_court']:.2f}"
        )


if __name__ == "__main__":
    main()
