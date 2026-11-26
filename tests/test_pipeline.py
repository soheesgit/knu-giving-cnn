import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from giving_cnn.data import image_transform, preprocess_rgb, read_rgb, split_indices
from giving_cnn.engine import class_metrics, load_checkpoint, run_epoch, save_checkpoint
from giving_cnn.model import GivingCNN


@pytest.fixture(autouse=True)
def initialize():
    torch.set_num_threads(2)
    torch.manual_seed(42)


def test_split_is_disjoint_complete_and_reproducible():
    train, val = split_indices(100, 20, 42)
    assert len(train) == 80 and len(val) == 20
    assert set(train).isdisjoint(val)
    assert set(train + val) == set(range(100))
    assert (train, val) == split_indices(100, 20, 42)
    assert (train, val) != split_indices(100, 20, 43)
    with pytest.raises(ValueError):
        split_indices(100, 100, 42)


def test_opencv_rgb_order_and_inference_normalization_match_evaluation(tmp_path):
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    path = tmp_path / "빨간색.png"
    Image.fromarray(rgb).save(path)
    decoded = read_rgb(path)
    assert np.array_equal(decoded, rgb)
    assert torch.equal(preprocess_rgb(decoded), image_transform()(Image.fromarray(rgb)))
    assert preprocess_rgb(rgb).shape == (3, 32, 32)
    with pytest.raises(ValueError):
        preprocess_rgb(np.zeros((32, 32), dtype=np.uint8))


def test_training_updates_weights_and_checkpoint_roundtrip(tmp_path):
    model = GivingCNN()
    images = torch.rand(8, 3, 32, 32)
    loader = DataLoader(TensorDataset(images, torch.arange(8)), batch_size=4)
    before = model.features[0].weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    metrics = run_epoch(model, loader, torch.device("cpu"), optimizer)
    assert not torch.equal(before, model.features[0].weight)
    assert np.isfinite(metrics["loss"]) and metrics["samples"] == 8
    assert sum(map(sum, metrics["confusion_matrix"])) == 8
    model.eval()
    with torch.no_grad():
        expected = model(images)
    path = tmp_path / "best.pt"
    save_checkpoint(path, model, 1, 0.5)
    restored, metadata = load_checkpoint(path, torch.device("cpu"))
    assert metadata["epoch"] == 1
    with torch.no_grad():
        assert torch.equal(expected, restored(images))


def test_metrics_use_sample_weights_and_correct_confusion_orientation():
    # 마지막 배치가 1개여도 배치 수가 아닌 전체 샘플 수로 평균 손실을 계산한다.
    logits = torch.tensor([[4., 0.], [0., 4.], [4., 0.]])
    labels = torch.tensor([0, 1, 1])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    metrics = run_epoch(nn.Identity(), loader, torch.device("cpu"), num_classes=2)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["loss"] == pytest.approx(nn.CrossEntropyLoss()(logits, labels).item())
    assert metrics["confusion_matrix"] == [[1, 0], [1, 1]]
    rows = class_metrics(metrics["confusion_matrix"], ["zero", "one"])
    assert rows[0]["precision"] == 0.5
    assert rows[0]["recall"] == 1.0
    assert rows[1]["support"] == 2


def test_checkpoint_rejects_wrong_class_order(tmp_path):
    path = tmp_path / "bad.pt"
    save_checkpoint(path, GivingCNN(), 1, 0.0)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["classes"] = list(reversed(checkpoint["classes"]))
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="classes"):
        load_checkpoint(path, torch.device("cpu"))


def test_empty_dataset_has_clear_failure():
    dataset = TensorDataset(torch.empty(0, 10), torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError, match="empty"):
        run_epoch(nn.Identity(), DataLoader(dataset), torch.device("cpu"))
