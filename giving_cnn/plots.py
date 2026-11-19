"""학습 기록과 혼동행렬을 파일로 저장한다. GUI는 사용하지 않는다."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES


def plot_history(history, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    for axis, metric in zip(axes, ["loss", "accuracy"]):
        for split in ["train", "val"]:
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history], marker="o", label=split)
        axis.set(xlabel="Epoch", ylabel=metric.title())
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_confusion(confusion, destination):
    cm = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    chart = ax.imshow(cm, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="True class", title="CIFAR-10 held-out test set")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(chart, ax=ax, shrink=0.8)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
