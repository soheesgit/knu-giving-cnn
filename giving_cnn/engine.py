"""학습, 지표 계산, 모델 저장/복원에 공통으로 사용하는 함수."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import CLASSES, IMAGE_SIZE, MEAN, STD
from .model import GivingCNN


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(request: str = "auto") -> torch.device:
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if request == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple MPS is not available")
    return torch.device(request)


def run_epoch(model, loader, device, optimizer=None, num_classes=10):
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
    total_loss, count = 0.0, 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            count += labels.size(0)
            pairs = labels.detach().cpu() * num_classes + logits.detach().argmax(1).cpu()
            confusion += torch.bincount(pairs, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    return {
        "loss": total_loss / count,
        "accuracy": confusion.diag().sum().item() / count,
        "samples": count,
        "confusion_matrix": confusion.tolist(),
    }


def class_metrics(confusion_matrix, classes=CLASSES):
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    rows = []
    for i, label in enumerate(classes):
        true_positive = int(cm[i, i])
        support = int(cm[i].sum())
        predicted = int(cm[:, i].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"class": label, "precision": precision, "recall": recall, "f1": f1, "support": support})
    return rows


def save_checkpoint(path: Path, model: GivingCNN, epoch: int, val_accuracy: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": "GivingCNN-v1",
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "classes": CLASSES,
        "image_size": IMAGE_SIZE,
        "normalization": {"mean": list(MEAN), "std": list(STD)},
        "epoch": epoch,
        "val_accuracy": val_accuracy,
    }, path)


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"architecture": "GivingCNN-v1", "classes": CLASSES, "image_size": IMAGE_SIZE,
                "normalization": {"mean": list(MEAN), "std": list(STD)}}
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Incompatible checkpoint: {key}")
    model = GivingCNN()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint
