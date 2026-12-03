"""실제 CSV/JSON에서 실험 보고서를 생성한다. 모델이나 지표를 수정하지 않는다."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/cifar10"))
    parser.add_argument("--output", type=Path, default=Path("docs/experiment_results.md"))
    args = parser.parse_args()
    config = json.loads((args.run_dir / "config.json").read_text())
    result = json.loads((args.run_dir / "test_metrics.json").read_text())
    with (args.run_dir / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    cm = result["confusion_matrix"]
    assert sum(map(sum, cm)) == result["samples"] == 10000
    assert sum(cm[i][i] for i in range(10)) / result["samples"] == result["accuracy"]
    assert result["selected_epoch"] == int(max(history, key=lambda row: float(row["val_accuracy"]))["epoch"])
    digest = hashlib.sha256((args.run_dir / "best.pt").read_bytes()).hexdigest()
    names = [row["class"] for row in result["per_class"]]
    mistakes = sorted([(cm[i][j], names[i], names[j]) for i in range(10) for j in range(10) if i != j], reverse=True)[:5]
    macro_f1 = sum(row["f1"] for row in result["per_class"]) / 10
    lines = [
        "# 실제 학습 및 평가 결과", "",
        "`scripts/summarize_run.py`가 실행 로그에서 생성한 보고서입니다. 가상의 정확도나 예시 수치를 사용하지 않았습니다.", "",
        "## 실험 조건", "",
        f"- 모델: GivingCNN-v1, 매개변수 {config['parameters']:,}개, 사전학습 가중치 미사용",
        "- 데이터: CIFAR-10, 학습 45,000장 / 검증 5,000장 / 별도 테스트 10,000장",
        f"- 학습: {config['epochs']} epochs, batch size {config['batch_size']}, 초기 학습률 {config['lr']}, seed {config['seed']}",
        f"- 장치: {config['actual_device']}, Python {config['python']}, PyTorch {config['torch']}, torchvision {config['torchvision']}",
        f"- 학습 시작(UTC): {config['started_at_utc']}",
        f"- 평가 완료(UTC): {result['completed_at_utc']}",
        f"- 총 실행 시간(데이터 최초 다운로드 제외): {result['total_seconds']:.1f}초", "",
        "## 결과", "",
        "| 항목 | 실제 측정값 |", "|---|---:|",
        f"| 검증 데이터로 선택한 epoch | {result['selected_epoch']} |",
        f"| 선택 모델의 검증 정확도 | {result['validation_accuracy']:.2%} |",
        f"| 테스트 정확도 | {result['accuracy']:.2%} |",
        f"| 테스트 평균 CrossEntropy 손실 | {result['loss']:.4f} |",
        f"| 테스트 macro F1 | {macro_f1:.4f} |", "",
        "테스트 데이터는 학습 및 체크포인트 선택에 사용하지 않았습니다. 최적 epoch는 검증 정확도로 선택했습니다. 아래 표의 마지막 epoch가 최적 epoch와 같지 않을 수 있습니다.", "",
        "## Epoch별 기록", "",
        "| Epoch | 학습 손실 | 학습 정확도 | 검증 손실 | 검증 정확도 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in history:
        lines.append(f"| {row['epoch']} | {float(row['train_loss']):.4f} | {float(row['train_accuracy']):.2%} | {float(row['val_loss']):.4f} | {float(row['val_accuracy']):.2%} |")
    lines += ["", "![학습 곡선](../artifacts/cifar10/learning_curves.png)", "", "## 클래스별 테스트 결과", "",
              "| 클래스 | Precision | Recall | F1 | 실제 샘플 수 |", "|---|---:|---:|---:|---:|"]
    for row in result["per_class"]:
        lines.append(f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |")
    lines += ["", "## 자주 발생한 오분류", "", "| 실제 클래스 | 예측 클래스 | 이미지 수 |", "|---|---|---:|"]
    for count, actual, predicted in mistakes:
        lines.append(f"| {actual} | {predicted} | {count} |")
    lines += ["", "![테스트 혼동행렬](../artifacts/cifar10/confusion_matrix.png)", "", "## 해석과 개선할 점", "",
              f"직접 구성한 CNN을 학습하고, 별도 테스트 이미지 10,000장에 대해 {result['accuracy']:.2%}의 정확도를 확인했습니다. 합성곱·ReLU·풀링의 역할을 코드와 연결하고, 학습한 가중치를 저장하여 다시 평가할 수 있도록 했습니다.", "",
              f"가장 많은 오분류 방향은 {mistakes[0][1]} → {mistakes[0][2]}({mistakes[0][0]}장)입니다. 이는 결과에서 관찰한 패턴이며, 원인이 형태·배경·해상도 중 무엇인지 확인하려면 해당 이미지를 따로 분석해야 합니다.", "",
              "한 seed로 한 번 실행한 결과이므로 보편적인 성능으로 일반화할 수 없습니다. 증강·Dropout·optimizer 각각의 기여도도 비교 실험 없이 단정하지 않았습니다. 다음 단계에서는 여러 seed 반복, 오분류 이미지 분석, 전이학습 모델과의 비교를 진행할 수 있습니다.", "",
              "## 원본 기록과 재현", "",
              "- `artifacts/cifar10/config.json`: 실행 환경과 하이퍼파라미터",
              "- `artifacts/cifar10/history.csv`: epoch별 원본 기록",
              "- `artifacts/cifar10/test_metrics.json`: 테스트 지표와 혼동행렬",
              "- `artifacts/cifar10/best.pt`: 실제 학습한 선택 모델의 가중치", "",
              f"가중치 SHA-256: `{digest}`", "",
              "```bash", "python -m giving_cnn.evaluate --checkpoint artifacts/cifar10/best.pt --data-dir data --download",
              "python scripts/summarize_run.py", "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(args.output)


if __name__ == "__main__":
    main()
