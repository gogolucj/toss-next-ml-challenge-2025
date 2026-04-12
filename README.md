# 토스 NEXT ML CHALLENGE — 광고 클릭 예측(CTR) 모델 개발

> **DACON 공식 대회** | [대회 링크](https://www.dacon.io/en/competitions/official/236575/overview/description)  
> **주최** : 토스(Toss) × DACON  
> **기간** : 2025.09.08 ~ 2025.10.13 09:59  
> **평가 지표** : ROC-AUC

---

## 목차

1. [대회 개요](#1-대회-개요)
2. [데이터](#2-데이터)
   - [2.1 파일 목록](#21-파일-목록)
   - [2.2 컬럼 상세](#22-컬럼-상세)
3. [실행 방법](#3-실행-방법)
   - [3.1 프로젝트 구조](#31-프로젝트-구조)
   - [3.2 학습 설정](#32-학습-설정)
   - [3.3 학습](#33-학습)
   - [3.4 모델 저장 및 로드](#34-모델-저장-및-로드)
4. [EDA 및 전처리](#4-eda-및-전처리)
   - [4.1 타깃 분포](#41-타깃-분포)
   - [4.2 범주형 피처 카디널리티](#42-범주형-피처-카디널리티)
   - [4.3 시퀀스 길이 분포](#43-시퀀스-길이-분포)
   - [4.4 전처리 파이프라인](#44-전처리-파이프라인)
   - [4.5 데이터 불균형 처리](#45-데이터-불균형-처리)
5. [모델](#5-모델)
   - [5.1 공용 빌딩 블록](#51-공용-빌딩-블록)
   - [5.2 SimpleMLP](#52-simplemlp)
   - [5.3 TabularSeqModelV1](#53-tabularseqmodelv1)
   - [5.4 TabularSeqModelDCN](#54-tabularseqmodeldcn)
   - [5.5 CTRModelLSTM](#55-ctrmodellstm)
   - [5.6 모델별 비교](#56-모델별-비교)
6. [학습 결과](#6-학습-결과)
   - [6.1 학습 곡선](#61-학습-곡선)
   - [6.2 실험 결과](#62-실험-결과)

---

## 1. 대회 개요

토스가 보유한 실제 광고 노출 로그를 바탕으로, **사용자가 광고를 클릭할 확률(CTR, Click-Through Rate)** 을 예측하는 이진 분류 문제이다.

| 항목 | 내용 |
|---|---|
| 태스크 | 이진 분류 (클릭=1 / 미클릭=0) |
| 평가 지표 | ROC-AUC |
| 대회 기간 | 2025.09.08 ~ 2025.10.13 09:59 |
| 입력 | 사용자 속성, 광고 속성, 행동 시퀀스 등 다수 피처 |
| 타깃 | `clicked` (0 또는 1) |

---

## 2. 데이터

> 데이터 다운로드 : [DACON 데이터 페이지](https://www.dacon.io/en/competitions/official/236575/data)

### 2.1 파일 목록

| 파일 | 샘플 수 | 컬럼 수 |
|---|---|---|
| `train.parquet` | — | 120 (`clicked` 포함) |
| `test.parquet` | 1,527,298 | 119 (`ID` 포함) |
| `sample_submission.csv` | — | 2 (`ID`, `clicked`) |

### 2.2 컬럼 상세

| 컬럼 | 설명 | 타입 |
|---|---|---|
| `clicked` | 클릭 여부 (타깃) | int (0/1) |
| `gender` | 사용자 성별 | 범주형 |
| `age_group` | 사용자 연령대 | 범주형 |
| `inventory_id` | 광고 지면 ID | 범주형 (고카디널리티) |
| `day_of_week` | 노출 요일 (0=월~6=일) | int |
| `hour` | 노출 시간 (0~23) | int |
| `l_feat_*` | 광고/지면 관련 수치 피처 그룹 | float |
| `l_feat_14` | 고카디널리티 범주형 피처 | 범주형 |
| `feat_a_*` ~ `feat_e_*` | 사용자/광고 피처 그룹 A~E | float |
| `history_a_*`, `history_b_*` | 과거 인기도 피처 | float |
| `seq` | 사용자 행동 이벤트 시퀀스 (콤마 구분, 시간 순) | string |

---

## 3. 실행 방법

### 3.1 프로젝트 구조

```
toss-next-ml-challenge-2025/
├── models.py                    # 모델 클래스 · 레지스트리 · 빌더 (단일 진실 소스)
├── 01_eda_preprocessing.ipynb   # EDA 및 전처리 파이프라인
├── 02_imbalance_handling.ipynb  # 클래스 불균형 처리 전략 비교
├── 03_model_training.ipynb      # 모델 학습 · 시각화 · 추론 · 제출
├── requirements.txt
├── data/                        # 원본 및 전처리 데이터 (Git 미추적)
│   ├── train.parquet
│   ├── train_preprocessed.parquet
│   ├── train_balanced.parquet
│   ├── test.parquet
│   ├── test_preprocessed.parquet
│   └── sample_submission.csv
├── models/                      # 학습된 모델 체크포인트 (Git 미추적)
│   └── {model_name}_{YYYYMMDDHHMM}.pt
├── figures/
│   ├── eda/                     # EDA 시각화
│   └── eval/                    # 학습 곡선 · 모델 비교 차트
└── submission/
    └── submission_{model_name}_{YYYYMMDDHHMM}.csv
```

| 파일 | 역할 |
|---|---|
| `models.py` | 모든 모델 클래스, `MODEL_REGISTRY`, `MODEL_KWARGS`, `build_model` 정의 |
| `01_eda_preprocessing.ipynb` | EDA, 결측치 처리, 인코딩 → `train/test_preprocessed.parquet` |
| `02_imbalance_handling.ipynb` | 불균형 처리 전략 비교 → `train_balanced.parquet` |
| `03_model_training.ipynb` | 학습, 학습곡선 시각화, 모델 저장/로드, 추론, 제출 파일 생성 |

### 3.2 학습 설정

```python
CFG = {
    'BATCH_SIZE'    : 1024,
    'EPOCHS'        : 5,
    'LEARNING_RATE' : 1e-3,
    'SEED'          : 42,
}
```

| 항목 | 설정 |
|---|---|
| 손실 함수 | `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)` |
| 옵티마이저 | AdamW (weight_decay=1e-5) |
| Train/Valid 분할 | 8:2 |
| 시드 고정 | `random`, `numpy`, `torch` 전역 고정 |
| 디바이스 | GPU (CUDA) / CPU 자동 선택 |

`pos_weight` 는 학습 데이터의 클래스 비율로 자동 계산해 다운샘플링 후 남은 잔여 불균형을 손실 함수에서 추가 보정한다.

모델 교체는 `MODEL_NAME` 한 줄만 수정한다.

```python
MODEL_NAME = 'ctrlstm'  # 'mlp' | 'v1' | 'dcn' | 'ctrlstm'
```

하이퍼파라미터는 `MODEL_KWARGS` 에서 실험별로 덮어쓸 수 있다.

```python
MODEL_KWARGS['ctrlstm']['dropout'] = 0.3  # 예시
```

### 3.3 학습

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 순서대로 노트북 실행
#    01 → data/train_preprocessed.parquet, test_preprocessed.parquet
#    02 → data/train_balanced.parquet
#    03 → models/*.pt, submission/*.csv, figures/eval/*.png
jupyter nbconvert --to notebook --execute 01_eda_preprocessing.ipynb
jupyter nbconvert --to notebook --execute 02_imbalance_handling.ipynb
jupyter nbconvert --to notebook --execute 03_model_training.ipynb
```

### 3.4 모델 저장 및 로드

학습 완료 후 `models/` 디렉토리에 체크포인트가 자동 저장된다.

```
models/
├── ctrlstm_202504121030.pt              # 단일 학습
└── benchmark_ctrlstm_202504121030.pt   # 전체 벤치마크
```

체크포인트에 포함된 정보:

| 키 | 내용 |
|---|---|
| `model_state_dict` | 학습된 가중치 |
| `model_name` | 모델 키 (`'ctrlstm'` 등) |
| `model_kwargs` | 모델 생성자 파라미터 |
| `general_col` / `group_col` | 피처 컬럼 구성 |
| `general_dim` / `group_dim` | 피처 차원 |
| `cfg` | 학습 하이퍼파라미터 |

저장된 모델 로드 및 추론:

```python
model, ckpt = load_model('models/ctrlstm_202504121030.pt', device='cuda')
# model 은 eval() 상태로 반환된다.
```

---

## 4. EDA 및 전처리

### 4.1 타깃 분포

클릭(1)보다 미클릭(0)이 압도적으로 많은 심각한 불균형 데이터이다.
모델이 0만 예측하는 방향으로 수렴하지 않도록 별도의 불균형 처리가 필요하다.

![타깃 분포](figures/eda/target_distribution.png)

### 4.2 범주형 피처 카디널리티

| 컬럼 | Train 고유값 | 비고 |
|---|---|---|
| `gender` | 3 | |
| `age_group` | ~10 | |
| `inventory_id` | 중간 | |
| `day_of_week` | 7 | |
| `hour` | 24 | |
| `l_feat_14` | 수천 이상 | Test OOV 존재 → Hash-Bucket |

![카디널리티 분포](figures/eda/cardinality.png)

### 4.3 시퀀스 길이 분포

사용자별 행동 시퀀스 길이가 불균일하다.
패딩 후 `pack_padded_sequence` 로 유효 구간만 LSTM/Transformer 에 입력한다.

![시퀀스 길이 분포](figures/eda/seq_length_distribution.png)

### 4.4 전처리 파이프라인

`01_eda_preprocessing.ipynb` 에서 수행하며 결과를 Parquet 으로 저장한다.

**기본 전처리**
- `day_of_week`, `hour` → int 타입 통일
- `gender` 결측치 → `"unknown"` 대체

**주기형 피처 Sin/Cos 인코딩**

시간과 요일은 순환 구조를 가지므로 단순 정수 인코딩은 거리 정보를 왜곡한다.
(예: 23시와 0시는 실제로 인접하지만 정수 거리는 23)

```
hour_sin      = sin(2π × hour / 24)
hour_cos      = cos(2π × hour / 24)
dayofweek_sin = sin(2π × day_of_week / 7)
dayofweek_cos = cos(2π × day_of_week / 7)
```

![시간 Sin/Cos 인코딩](figures/eda/cyclical_encoding.png)

**저카디널리티 Label Encoding**

`gender`, `age_group` 등 고유값이 적은 범주형 컬럼은 LabelEncoder 로 처리한다.
Test 에만 등장하는 미지 카테고리는 `-1` 로 마킹한다.

**고카디널리티 Hash-Bucket Encoding (`l_feat_14`)**

OOV 가 존재하는 고카디널리티 컬럼에 아래 전략을 적용한다.

| 인덱스 범위 | 처리 방식 |
|---|---|
| 0 | PAD (임베딩 레이어 예약) |
| 1 ~ K | 상위 TOPK 카테고리 직접 매핑 |
| K+1 ~ | OOV 를 mmh3 해시로 버킷에 균등 분산 |

### 4.5 데이터 불균형 처리

`02_imbalance_handling.ipynb` 에서 세 가지 전략을 비교한다.

| 전략 | 설명 | 장점 | 단점 |
|---|---|---|---|
| **다운샘플링** | 다수 클래스(0)를 소수 클래스(1) × N배로 축소 | 빠른 학습, 메모리 절약 | 다수 클래스 정보 손실 |
| **업샘플링** | 소수 클래스(1)를 복원 추출로 증가 | 원본 데이터 전체 활용 | 동일 샘플 반복으로 과적합 위험 |
| **Loss 가중치** | `BCEWithLogitsLoss(pos_weight=n0/n1)` | 데이터 변경 없이 보정 | 학습 불안정 가능성 |

**최종 선택** : 다운샘플링(0:1 = 2:1) + `pos_weight` 으로 잔여 불균형 보정

![불균형 처리 전략 비교](figures/eval/imbalance_strategy_comparison.png)

---

## 5. 모델

`models.py` 에 단순한 구조부터 복잡한 구조 순으로 정의되어 있다.
모델 1~4 의 `forward` 시그니처는 `(x_general, x_group, x_seq, seq_len)` 으로 통일한다.

### 5.1 공용 빌딩 블록

| 클래스 | 역할 |
|---|---|
| `CrossLayer` | DCN v1 스타일 명시적 피처 교차. 수식: $x_{l+1} = x_0 \odot (w^\top x_l) + b + x_l$ |
| `SeqLSTMEncoder` | 패딩 시퀀스를 고정 벡터로 요약. bidir 옵션으로 양방향 지원 |

### 5.2 SimpleMLP

시퀀스를 사용하지 않는 순수 MLP 베이스라인.
시퀀스 인코딩의 기여도를 측정하기 위한 기준점으로 사용한다.

```
x_general [B, G] ┐
                  ├─ cat ─► [B, G+H] ─► Linear→ReLU→Drop (×N) ─► logit [B]
x_group   [B, H] ┘
```

| 하이퍼파라미터 | 기본값 |
|---|---|
| hidden_units | (512, 256, 128) |
| dropout | 0.2 |

### 5.3 TabularSeqModelV1

BatchNorm + 인라인 LSTM + Deep MLP.
피처 교차 없이 concat → MLP 구조로 시퀀스 인코딩 기준을 설정한다.

```
x_general [B, G] ┐
                  ├─ cat ─► BatchNorm ─► [B, G+H] ──────────────────────┐
x_group   [B, H] ┘                                                       ├─ cat ─► MLP ─► logit [B]
x_seq     [B, T] ──────────────────────────► LSTM ─► h_n [B, lstm_h] ──┘
```

| 하이퍼파라미터 | 기본값 |
|---|---|
| lstm_hidden | 32 |
| mlp_hidden | (1024, 512, 256, 128) |
| dropout | 0.2 |

### 5.4 TabularSeqModelDCN

그룹별 선형 투영 + 인라인 LSTM + CrossLayer.
압축된 표현에서 DCN 스타일 피처 교차를 명시적으로 학습한다.

```
x_general [B, G] ──► Linear→ReLU→LayerNorm ──► [B, gp] ──┐
x_group   [B, H] ──► Linear→ReLU→LayerNorm ──► [B, hp] ──┼─ cat ─► x0 [B, fused]
x_seq     [B, T] ──► LSTM ──► h_n ──────────── [B, lh] ──┘
                                                               │
                         x0 ──► CrossLayer × N ──► xl ──► MLP ─► logit [B]
```

| 하이퍼파라미터 | 기본값 |
|---|---|
| general_proj_dim | 32 |
| group_proj_dim | 32 |
| lstm_hidden | 64 |
| num_cross_layers | 2 |
| mlp_hidden | (256, 128) |
| dropout | 0.2 |

### 5.5 CTRModelLSTM

SeqLSTMEncoder 모듈화 + 양방향 LSTM + CrossLayer + 경량 MLP.
TabularSeqModelDCN 에서 투영 레이어를 제거하고 시퀀스 인코더를 재사용 가능한 모듈로 분리한다.

```
x_general [B, G] ──► BatchNorm ─────────────────────────────────────────┐
x_group   [B, H] ──► BatchNorm ─────────────────────────────────────────┼─ cat ─► x0 [B, fused]
x_seq     [B, T] ──► SeqLSTMEncoder(bidir=True) ──► [B, lstm_h×2] ─────┘
                                                                            │
                              x0 ──► CrossLayer × N ──► xl ──► MLP ──► logit [B]
```

| 하이퍼파라미터 | 기본값 |
|---|---|
| lstm_hidden | 64 |
| bidir | True |
| num_cross_layers | 3 |
| mlp_hidden | 128 |
| dropout | 0.2 |

### 5.6 모델별 비교

| 키 | 클래스 | 시퀀스 인코더 | 피처 교차 |
|---|---|---|---|
| `mlp` | SimpleMLP | 없음 | 없음 |
| `v1` | TabularSeqModelV1 | LSTM (단방향) | 없음 |
| `dcn` | TabularSeqModelDCN | LSTM (단방향) | CrossLayer |
| `ctrlstm` | CTRModelLSTM | LSTM (양방향) | CrossLayer |

---

## 6. 학습 결과

### 6.1 학습 곡선

**학습 곡선 (단일 모델)**

학습 완료 후 Train/Val Loss 와 Train/Val AUC 를 에폭별로 시각화한다.
`figures/eval/{model_name}_{YYYYMMDDHHMM}_learning_curve.png` 에 저장된다.

![학습 곡선](figures/eval/ctrlstm_202604120352_learning_curve.png)

**전체 모델 비교 (벤치마크)**

등록된 모든 모델의 Train/Val Loss 와 Train/Val AUC 를 에폭별로 나란히 비교한다.  
저장된 `benchmark_*_metrics.json` 을 기반으로 독립적으로 재생성 가능하다.  
`figures/eval/model_comparison_{YYYYMMDDHHMM}.png` 에 저장된다.

![모델별 학습 지표 비교](figures/eval/model_comparison_202604120352.png)

### 6.2 실험 결과

> `03_model_training.ipynb` — 전체 모델 벤치마크 실행 결과  
> 학습 조건: Epochs=5, Batch=1024, LR=1e-3, Train/Valid=8:2, Seed=42

| 키 | 클래스 | Best Val AUC | 최고 에폭 | Best Val Loss |
|---|---|---|---|---|
| `mlp` | SimpleMLP | 0.6392 | 5 | 0.8753 |
| `v1` | TabularSeqModelV1 | **0.7267** | 4 | 0.8079 |
| `dcn` | TabularSeqModelDCN | 0.6835 | 5 | 0.8450 |
| `ctrlstm` | CTRModelLSTM | 0.7191 | 5 | 0.8173 |

- **최고 성능**: `v1` (TabularSeqModelV1) — Val AUC **0.7267**
- 시퀀스 인코딩이 없는 `mlp` 는 AUC 0.639 로 베이스라인 역할

