<p align="center">
  <img src="assets/hero.svg" alt="Giving Vision Lab — 정확도 74.29%, 별도 테스트 이미지 10,000장, 검증 테스트 6개 통과" width="100%" />
</p>

<h1 align="center">기빙 컴퓨터비전 스터디</h1>

<p align="center">
  <strong>배운 개념을 직접 구현하고, 실제 실험 결과로 확인하기.</strong>
</p>

<p align="center">
  <a href="#quick-start">빠른 시작</a> &nbsp; / &nbsp;
  <a href="docs/experiment_results.md">실험 결과</a> &nbsp; / &nbsp;
  <a href="docs/learning_notes.md">학습 기록</a> &nbsp; / &nbsp;
  <a href="artifacts/cifar10/">모델과 가중치</a>
</p>

---

KNU 학습공동체 **기빙**의 「컴퓨터비젼」 학습계획을 바탕으로 만든 PyTorch 이미지 분류 프로젝트입니다. 합성곱·활성화 함수·풀링을 직접 연결해 CNN을 구현하고, 학습부터 평가·결과 해석·단일 이미지 추론까지 실행합니다.

신청서에는 데이터셋이 지정되어 있지 않아 공개 벤치마크인 **CIFAR-10**을 사용했습니다. 32×32 RGB 이미지를 비행기, 자동차, 새, 고양이, 사슴, 개, 개구리, 말, 배, 트럭의 10종으로 분류합니다. 공모전 아이디어와는 별도의 컴퓨터비전 학습 결과물입니다.

## 실행 결과

**8 epochs 학습 후 별도 테스트 이미지 10,000장에서 정확도 74.29%, 평균 손실 0.7284를 확인했습니다.** 검증 정확도는 74.70%입니다. 저장한 가중치를 CPU에서 다시 불러 평가했을 때도 테스트 정확도는 74.29%로 같았습니다. 구현·검증일은 2026년 12월 8일입니다.

실제 학습 기록과 모델 가중치는 [`artifacts/cifar10/`](artifacts/cifar10/)에 저장합니다. 최종 수치와 해석은 [실험 결과 보고서](docs/experiment_results.md)를 참고하세요. 원본 데이터셋은 저장소에 포함하지 않습니다.

![학습 및 검증 손실과 정확도](artifacts/cifar10/learning_curves.png)

<details>
<summary><strong>어떤 클래스를 헷갈렸을까요? — 혼동행렬 펼치기</strong></summary>

행은 실제 클래스, 열은 예측 클래스입니다. 이번 실행에서는 고양이를 개로 분류한 경우가 218장으로 가장 많았습니다.

![테스트 혼동행렬](artifacts/cifar10/confusion_matrix.png)

</details>

<a id="quick-start"></a>

## 빠른 시작

Python 3.12 이상을 사용합니다. 실제 검증 환경과 라이브러리 버전은 `artifacts/cifar10/config.json`과 `requirements.txt`에 기록합니다. CUDA 또는 Apple MPS를 사용할 수 있으면 자동으로 선택하고, 없으면 CPU로 실행합니다.

```bash
git clone https://github.com/soheesgit/knu-giving-cnn.git
cd knu-giving-cnn
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

Windows에서는 가상환경을 `.venv\Scripts\activate`로 활성화합니다.

### 저장된 가중치로 평가하기

첫 실행은 `--download`로 CIFAR-10을 다운로드합니다. 인터넷 연결과 데이터 저장 공간이 필요합니다.

```bash
python -m giving_cnn.evaluate \
  --checkpoint artifacts/cifar10/best.pt \
  --data-dir data --download \
  --output runs/reproduced_test.json
```

### 직접 학습하기

```bash
python -m giving_cnn.train \
  --download --epochs 8 --batch-size 128 --seed 42 \
  --data-dir data --output-dir runs/my_experiment
```

`--device cpu`, `--device mps`, `--device cuda`로 실행 장치를 지정할 수 있습니다. 기존 결과와 섞이지 않도록 비어 있지 않은 출력 폴더에는 학습 결과를 덮어쓰지 않습니다. 같은 seed로 데이터 분할을 재현하지만, 장치와 라이브러리 차이로 학습 수치는 조금 달라질 수 있습니다.

### 이미지 한 장 추론하기

```bash
python -m giving_cnn.predict \
  --checkpoint artifacts/cifar10/best.pt \
  --image /path/to/image.png \
  --output runs/prediction.json \
  --visualize runs/features.png
```

OpenCV로 이미지 파일을 읽어 BGR을 RGB로 바꾸고 32×32로 조정합니다. 학습·평가와 같은 평균·표준편차로 정규화한 뒤 상위 3개 예측을 출력합니다. 시각화 파일에는 입력 이미지, Canny 경계, CNN 첫 블록의 평균 특징맵이 나란히 표시됩니다. 이 특징맵은 학습된 반응을 살펴보는 자료이며, 예측 원인을 확정하는 설명 기법은 아닙니다.

이미지 파일 없이 다운로드된 테스트 샘플을 지정할 수도 있습니다.

```bash
python -m giving_cnn.predict \
  --checkpoint artifacts/cifar10/best.pt \
  --test-index 0 --data-dir data --output runs/test_sample_prediction.json
```

## 모델과 학습 방식

| 단계 | 구성 | 출력 크기(배치 제외) |
|---|---|---|
| 입력 | RGB 이미지 정규화 | 3×32×32 |
| 특징 추출 1 | Conv 3×3 → BatchNorm → ReLU → MaxPool | 32×16×16 |
| 특징 추출 2 | Conv 3×3 → BatchNorm → ReLU → MaxPool | 64×8×8 |
| 특징 추출 3 | Conv 3×3 → BatchNorm → ReLU → MaxPool | 128×4×4 |
| 분류 | Flatten → Linear(128) → ReLU → Dropout(0.3) → Linear(10) | 10개 logits |

- CIFAR-10 학습 이미지 50,000장을 seed 42로 섞어 **학습 45,000장 / 검증 5,000장**으로 분리합니다.
- RandomCrop과 RandomHorizontalFlip은 학습 데이터에만 적용합니다.
- CrossEntropyLoss, Adam, weight decay, cosine learning-rate decay를 사용합니다.
- 검증 정확도가 가장 높은 epoch의 가중치를 선택합니다. 테스트 10,000장은 선택 완료 후 평가합니다.
- 정확도, 평균 손실, 클래스별 precision·recall·F1, 혼동행렬을 저장합니다.
- 출력 softmax 값은 모델 내부의 상대적인 점수이며, 보정된 확신도나 정답 보장은 아닙니다.

## 학습계획과 연결

스터디 일정에 맞춰 정리한 커밋 구성과 날짜 표기 방식은 [일정 기록](docs/study_schedule.md)에서 확인할 수 있습니다.

| 계획의 학습 내용 | 구현한 부분 |
|---|---|
| OpenCV 기초 및 특징 추출·검출 | 이미지 읽기, 색상 변환, 크기 조정, Canny 경계 시각화 |
| 인공신경망 및 경사하강법 | 손실 계산, 역전파, Adam을 통한 가중치 갱신 |
| Convolution·Activation·Pooling | 사전학습 가중치 없이 CNN 3개 블록 직접 구성 |
| PyTorch CNN 구현 및 결과 분석 | 학습·검증 루프, 손실·정확도 그래프, 혼동행렬 |
| 모델 개발 및 GitHub 공개 | 코드, 실제 가중치, 실행 환경, 재현 명령, 실험 결과 정리 |

전이학습과 생성비전은 이번 모델의 구현 범위에 포함하지 않았습니다. 다음 실험에서는 사전학습 모델과 직접 구성한 CNN을 비교할 수 있습니다. 자세한 학습 연결과 개선 과제는 [학습 기록](docs/learning_notes.md)에 정리했습니다.

## 파일 구성

```text
giving_cnn/
  model.py       CNN 구조
  data.py        분할·증강·정규화·OpenCV 전처리
  engine.py      학습·평가·체크포인트
  train.py       학습 실행 및 그래프 저장
  evaluate.py    저장한 모델의 테스트 평가
  predict.py     이미지 추론 및 특징 시각화
  plots.py       학습 곡선과 혼동행렬
tests/           데이터 분리, 전처리, 지표, 학습·복원 검증
artifacts/       실제 학습 결과와 가중치
docs/            실험 결과 및 학습 기록
```

## 검증

테스트에는 외부 데이터 다운로드가 필요하지 않습니다.

```bash
python -m pytest -q
```

학습/검증 분리, OpenCV 색상 순서, 평가·추론 정규화 일치, 역전파에 따른 가중치 변경, 체크포인트 복원, 샘플 수에 따른 손실 평균, 혼동행렬 방향을 검증합니다. 실제 데이터 학습과 저장 가중치 재평가는 별도로 수행합니다.

현재 검증 결과: 테스트 **6개 통과**, 실제 테스트 데이터 10,000장에 대한 CPU 재평가 완료, 같은 이미지의 파일 입력과 데이터셋 인덱스 입력 예측 일치. 기록은 [`artifacts/cifar10/verification.json`](artifacts/cifar10/verification.json)에 있습니다.

## 한계

이 모델은 작은 벤치마크용 학습 모델입니다. 임의의 고해상도 사진, CIFAR-10에 없는 물체, 여러 물체가 함께 있는 이미지에서도 10종 중 하나를 출력합니다. 객체 위치 검출이나 새로운 클래스 판별 기능은 없습니다. 단일 seed·단일 실행 결과이므로 여러 번의 실험으로 확인한 성능으로 해석하면 안 됩니다.

## 참고

- [PyTorch 공식 이미지 분류 학습 안내](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- [CIFAR-10 원본 데이터셋 안내](https://www.cs.toronto.edu/~kriz/cifar.html)
- Alex Krizhevsky (2009), [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), Chapter 3.
- [torchvision CIFAR10 API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html)

프로젝트 코드의 라이선스는 MIT입니다. 원본 데이터셋과 라이브러리의 권리는 각 제공자에게 있습니다.
