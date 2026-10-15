"""학습/검증을 분리하고 학습용 데이터에만 증강을 적용한다."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
IMAGE_SIZE = 32


def image_transform(training: bool = False):
    operations = []
    if training:
        operations += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    return transforms.Compose(operations + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def preprocess_rgb(rgb: np.ndarray) -> torch.Tensor:
    """OpenCV로 읽은 영상을 RGB uint8로 전달받아 평가와 같은 정규화를 적용한다."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.size == 0:
        raise ValueError("Expected a non-empty H×W×3 uint8 RGB image")
    resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return image_transform()(Image.fromarray(resized))


def read_rgb(path: str | Path) -> np.ndarray:
    # imdecode는 한글이 포함된 파일 경로도 처리한다.
    path = Path(path)
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def split_indices(total: int, val_size: int, seed: int):
    if not 0 < val_size < total:
        raise ValueError("val_size must be between 1 and total - 1")
    indices = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[val_size:], indices[:val_size]


def make_loaders(data_dir: Path, batch_size: int, seed: int, download: bool):
    train_data = datasets.CIFAR10(data_dir, train=True, download=download, transform=image_transform(True))
    val_data = datasets.CIFAR10(data_dir, train=True, download=False, transform=image_transform())
    train_indices, val_indices = split_indices(len(train_data), 5000, seed)
    train = Subset(train_data, train_indices)
    val = Subset(val_data, val_indices)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def test_loader(data_dir: Path, batch_size: int = 256, download: bool = False):
    test_data = datasets.CIFAR10(data_dir, train=False, download=download, transform=image_transform())
    return DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)
