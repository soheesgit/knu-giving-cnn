"""python -m giving_cnn.train --download --epochs 8"""

import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from .data import make_loaders, test_loader
from .engine import class_metrics, load_checkpoint, run_epoch, save_checkpoint, seed_everything, select_device
from .model import GivingCNN
from .plots import plot_confusion, plot_history


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train GivingCNN on CIFAR-10 with a held-out validation split")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cifar10"))
    parser.add_argument("--epochs", type=positive_int, default=8)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.lr <= 0 or not np.isfinite(args.lr):
        parser.error("--lr must be finite and positive")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("--seed must be between 0 and 2**32 - 1")
    # 기존 결과의 일부를 덮어써서 다른 실행 기록과 섞이지 않도록 한다.
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir is not empty; select a new directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    device = select_device(args.device)
    print(f"Device: {device}; training/validation/test = 45000/5000/10000", flush=True)
    train, val = make_loaders(args.data_dir, args.batch_size, args.seed, args.download)
    model = GivingCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"started_at_utc": datetime.now(timezone.utc).isoformat(), "actual_device": str(device),
                   "python": platform.python_version(), "platform": platform.platform(),
                   "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                   "numpy": np.__version__, "opencv": cv2.__version__,
                   "train_samples": len(train.dataset), "validation_samples": len(val.dataset),
                   "optimizer": "Adam", "weight_decay": 1e-4,
                   "scheduler": "CosineAnnealingLR", "parameters": sum(p.numel() for p in model.parameters())})
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    history, best_accuracy = [], -1.0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_result = run_epoch(model, train, device, optimizer)
        val_result = run_epoch(model, val, device)
        history.append({"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                        "train_loss": train_result["loss"], "train_accuracy": train_result["accuracy"],
                        "val_loss": val_result["loss"], "val_accuracy": val_result["accuracy"],
                        "seconds": time.perf_counter() - epoch_started})
        if val_result["accuracy"] > best_accuracy:
            best_accuracy = val_result["accuracy"]
            save_checkpoint(args.output_dir / "best.pt", model, epoch, best_accuracy)
        with (args.output_dir / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        scheduler.step()
        row = history[-1]
        print(f"Epoch {epoch}/{args.epochs}: train loss={row['train_loss']:.4f}, "
              f"acc={row['train_accuracy']:.2%}; val loss={row['val_loss']:.4f}, "
              f"acc={row['val_accuracy']:.2%}; {row['seconds']:.1f}s", flush=True)
    # 테스트 데이터는 검증 정확도로 최적 체크포인트를 고른 다음에만 평가한다.
    model, checkpoint = load_checkpoint(args.output_dir / "best.pt", device)
    test = test_loader(args.data_dir, args.batch_size, download=args.download)
    result = run_epoch(model, test, device)
    result.update({"selected_epoch": checkpoint["epoch"], "validation_accuracy": best_accuracy,
                   "total_seconds": time.perf_counter() - started,
                   "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "per_class": class_metrics(result["confusion_matrix"])})
    (args.output_dir / "test_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_history(history, args.output_dir / "learning_curves.png")
    plot_confusion(result["confusion_matrix"], args.output_dir / "confusion_matrix.png")
    print(f"Held-out test: accuracy={result['accuracy']:.2%}, loss={result['loss']:.4f}, "
          f"n={result['samples']}; saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
