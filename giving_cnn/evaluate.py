"""저장한 가중치로 테스트 지표를 다시 계산한다."""

import argparse
import json
from pathlib import Path

import torch

from .data import test_loader
from .engine import class_metrics, load_checkpoint, run_epoch, select_device


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved GivingCNN checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = select_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    result = run_epoch(model, test_loader(args.data_dir, download=args.download), device)
    result["selected_epoch"] = checkpoint["epoch"]
    result["per_class"] = class_metrics(result["confusion_matrix"])
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
