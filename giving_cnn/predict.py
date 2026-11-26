"""단일 이미지 추론 및 OpenCV 경계/CNN 특징맵 시각화."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .data import CLASSES, preprocess_rgb, read_rgb
from .engine import load_checkpoint, select_device


def visualize(rgb, model, tensor, destination, label):
    from .plots import plt
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    with torch.no_grad():
        # 첫 합성곱 블록의 채널 평균. 학습된 특징이며 설명 가능성의 증명은 아니다.
        feature = model.features[:4](tensor)[0].mean(0).cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title(f"Input / prediction: {label}")
    axes[1].imshow(edges, cmap="gray")
    axes[1].set_title("OpenCV Canny edges")
    axes[2].imshow(feature, cmap="viridis")
    axes[2].set_title("CNN first block / channel mean")
    for axis in axes:
        axis.axis("off")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Predict one image using GivingCNN")
    parser.add_argument("--checkpoint", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path)
    group.add_argument("--test-index", type=int)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--visualize", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = select_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device)
    truth = None
    if args.image:
        rgb = read_rgb(args.image)
    else:
        dataset = CIFAR10(args.data_dir, train=False, download=False)
        if not 0 <= args.test_index < len(dataset):
            parser.error(f"--test-index must be between 0 and {len(dataset) - 1}")
        image, index = dataset[args.test_index]
        rgb, truth = np.asarray(image), CLASSES[index]
    tensor = preprocess_rgb(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = model(tensor).softmax(1)[0].cpu()
    values, indices = probabilities.topk(3)
    result = {"prediction": CLASSES[indices[0].item()], "ground_truth": truth,
              "top3": [{"class": CLASSES[i.item()], "softmax_probability": p.item()}
                       for p, i in zip(values, indices)]}
    if args.visualize:
        visualize(rgb, model, tensor, args.visualize, result["prediction"])
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
