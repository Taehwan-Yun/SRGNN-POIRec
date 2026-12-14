# SRGNN-POIRec — 세션 그래프 신경망 기반 다음 방문 장소 추천

사용자가 지금까지 방문한 장소(POI, Point of Interest) 순서를 하나의 세션 그래프로 보고, 다음에 방문할 장소를 추천하는 SR-GNN(Wu et al., AAAI 2019) 실험 코드입니다. 하나은행 앱 MAU를 늘리기 위한 생활 밀착형 디지털 서비스 개발 프로젝트(DigitalHana)에서, 모임 관리 서비스에 붙일 장소 추천 기능으로 만들었습니다.

![SR-GNN 기반 POI 추천 모델](https://github.com/user-attachments/assets/d9f654bb-c63e-4d2d-81bc-2c0bc426bdc3)

- 데이터 설명: [data/README.md](data/README.md)
- 평가 방식, 학습률·하이퍼파라미터 탐색, seed별 결과: [EXPERIMENTS.md](EXPERIMENTS.md)

## 목차

1. [환경 설치](#환경-설치)
2. [디렉토리 구조](#디렉토리-구조)
3. [실행 방법](#실행-방법)
4. [성능 비교](#성능-비교)
5. [참고문헌](#참고문헌)

## 환경 설치

Python 3.10 이상이 필요합니다. 데이터가 작아(세션 2천여 개) CPU에서도 한 번 학습이 1분 안에 끝납니다.

```bash
conda create -n srgnn python=3.11
conda activate srgnn
pip install -r requirements.txt
```

- GPU를 쓰려면 [PyTorch 설치 안내](https://pytorch.org)에서 CUDA 버전에 맞는 torch를 먼저 설치한 뒤 위 명령을 실행합니다.
- 설치 확인: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`

## 디렉토리 구조

```
SRGNN-POIRec/
├── README.md
├── EXPERIMENTS.md          평가 방식, 학습률·하이퍼파라미터 탐색 과정, seed별 결과표
├── requirements.txt
├── run.py                  실행 진입점(한 번의 학습·평가)
├── experiments.sh          README 성능 비교표와 EXPERIMENTS.md 결과표(70런)를 다시 만드는 스크립트
├── lr_sweep.sh             학습률을 고른 첫 탐색(960런)을 다시 돌리는 스크립트(MODEL=GRU4Rec 등이면 그 비교 모델)
├── hp_sweep.sh             SRGNN의 배치 크기·L2·hidden 크기 등과 학습률을 함께 고른 탐색(약 1,100런)을 다시 돌리는 스크립트(MODEL 변수 같음)
├── config/                 config.yaml(학습 설정), models/<모델>.yaml(모델별 설정: SRGNN, GRU4Rec, ItemKNN, BPRMF)
├── data/                   dataset.py(데이터 읽기·검증 분할·세션 그래프), train.pkl, test.pkl, all_train_seq.pkl
├── models/                 srgnn.py(SR-GNN 모델), 비교 모델 gru4rec.py(GRU4Rec), itemknn.py(Item-KNN), bprmf.py(BPR-MF)
├── exp/                    exp_recommendation.py(학습·검증·시험 루프)
├── utils/                  인자 정의(args.py), 설정 읽기(setup.py), 지표(metrics.py), 결과 파일·seed 요약(results.py)
├── tables/                 lr_sweep.py·hp_sweep.py(탐색 결과표 만들기), lr_sweep.csv·hp_sweep.csv(그 결과), *_<비교 모델>.csv(비교 모델)
└── results/                실행 결과(git에 올리지 않음)
```

## 실행 방법

저장소 루트에서 실행합니다.

```bash
python -B run.py [인자 ...]
```

- 모든 인자와 설명: `python -B run.py --help`, 자주 쓰는 인자는 아래 [인자 설명](#인자-설명)에 있습니다.
- 값의 우선순위는 **명령줄 인자 > 모델 설정(`config/models/<모델>.yaml`) > 기본 설정(`config/config.yaml`) > 코드 기본값(`utils/args.py`)** 순입니다. `config/config.yaml`에는 모든 모델이 함께 쓰는 코드 기본값(원래 노트북의 batch 16, hidden 80, epoch 30, L2 1e-5, patience 10에 학습률만 0.007에서 시작해 epoch 3, 6, 9, …마다 0.5배로 바꾼 값)이 들어 있고, 모델별 설정 파일이 그 모델에만 값을 덮어씁니다.
  - **SR-GNN**(`config/models/SRGNN.yaml`): 검증 셋으로 고른 **batch 64, lr 0.015(epoch 3, 6, 9, …마다 0.5배), L2 0.01, hidden 80**, GNN step 1, nonhybrid([EXPERIMENTS.md](EXPERIMENTS.md#하이퍼파라미터-설정) 참고).
  - 비교 모델: `config/models/GRU4Rec.yaml`, `config/models/BPRMF.yaml`(학습률 등 포함), `config/models/ItemKNN.yaml`.
  - `--config none`이면 설정 파일을 읽지 않고 코드 기본값만 씁니다(SR-GNN은 이번 튜닝 전 설정). 모든 실행에 쓸 값은 설정 파일에서 바꿉니다.
- 결과는 `<output_dir>/<exp_name>/<model>/run_<seed>/`에 생깁니다.
  - `config.json`: 쓰인 모든 인자와 데이터 크기
  - `training.csv`: epoch별 학습률, 학습 손실(배치 평균), 검증(또는 시험) 지표
  - `checkpoint.pth`: 고른 epoch의 가중치
  - `metrics.json`: 최종 지표. 이 파일이 있는 폴더(끝난 런)에는 다시 쓰지 않고 멈춥니다.
  - 실험 폴더 `<output_dir>/<exp_name>/summary.csv`: 그 실험의 끝난 런을 seed별 한 줄씩 모으고 평균(mean)·표준편차(std)·중앙값(median)을 붙인 표로, 런이 끝날 때마다 다시 만듭니다. 한 `exp_name`에는 설정 하나를 seed만 바꿔 돌립니다. 설정이 다른 런이 섞이면 경고를 내고, 다른 설정을 열로 보여 주며, 평균·표준편차·중앙값 줄은 붙이지 않습니다.
- epoch 번호는 1부터 셉니다.

### 실행 예시

```bash
# 1) 기본 설정: 학습 세션의 10%를 검증용으로 떼어 epoch를 고르고, 시험 셋은 마지막에 한 번 평가
python -B run.py
# → results/basic/SRGNN/run_0/

# 2) README 성능 비교표와 EXPERIMENTS.md 결과표 다시 만들기(seed 0–9 × SRGNN 설정 4개와 비교 모델 3개, CPU에서 10분 안팎)
bash experiments.sh
# → results/main/valid/summary.csv(SRGNN, GRU4Rec, ItemKNN, BPRMF), results/main/lr_only/summary.csv,
#   results/main/notebook/summary.csv, results/main/notebook_protocol/summary.csv
#   중간에 멈췄으면 같은 명령으로 이어서 돌립니다. 끝난 런은 'metrics.json exists' 메시지만 내고 건너뜁니다.
#   처음부터 다시: OUT=results/main2 bash experiments.sh, seed 일부만: SEEDS="0 1 2" bash experiments.sh

# 3) 설정 하나를 seed 여러 개로(결과는 results/hybrid/summary.csv에 모임)
for s in 0 1 2 3 4; do python -B run.py --hybrid --seed $s --exp_name hybrid; done

# 4) 원래 노트북과 같은 학습 설정과 평가 방식(검증 셋 없음, EXPERIMENTS.md 참고)
python -B run.py --valid_portion 0 --batch_size 16 --lr 0.001 --lr_dc 0.1 --l2 1e-5 --exp_name notebook_protocol

# 5) 빠른 동작 확인(2 epoch, 배치 5개)
python -B run.py --epochs 2 --max_batches 5 --output_dir /tmp/srgnn_smoke

# 6) 학습률을 고른 첫 탐색 다시 돌리기(96개 설정 × seed 10개, CPU 4코어에서 1시간 15분 안팎)
bash lr_sweep.sh
# → results/lr_sweep/<설정>/summary.csv, tables/lr_sweep.csv(설정별 표, 검증 Recall@20 평균 순)
#   비교 모델의 학습률 탐색: MODEL=GRU4Rec bash lr_sweep.sh → tables/lr_sweep_GRU4Rec.csv (BPRMF도 같음)

# 7) SR-GNN 설정(배치 크기, L2, hidden 크기 등과 학습률)을 고른 탐색 다시 돌리기(약 1,100런, CPU 4코어에서 1시간 30분 안팎)
bash hp_sweep.sh
# → results/hp_sweep/<설정>/summary.csv, tables/hp_sweep.csv(설정별 표), 확인용 results/hp_sweep_holdout/
#   비교 모델에도 같은 후보·규칙으로: MODEL=GRU4Rec bash hp_sweep.sh → tables/hp_sweep_GRU4Rec.csv (BPRMF도 같음)

# 8) 비교 모델(설정은 config/models/<모델>.yaml)
python -B run.py --model GRU4Rec
python -B run.py --model ItemKNN
python -B run.py --model BPRMF
```

### 인자 설명

| 인자 | 설명 | 기본값 |
|---|---|---|
| `--model` | 모델: `SRGNN`, 비교 모델 `GRU4Rec`, `ItemKNN`, `BPRMF` | SRGNN |
| `--valid_portion` | 검증용으로 떼는 학습 세션 비율(0과 1 사이). `0`이면 노트북 방식 | 0.1 |
| `--select_metric` | epoch를 고르는 지표(`recall`, `mrr`, `ndcg`, 가장 큰 `--topk`에서) | recall |
| `--seed` | 초기 가중치·배치 순서·검증 분할의 seed | 0 |
| `--epochs`, `--patience` | 최대 epoch 수, 나아지지 않으면 멈출 때까지의 epoch 수 | 30, 10 |
| `--lr`, `--lr_dc`, `--lr_dc_step`, `--l2` | 학습률, 감쇠 배율, 감쇠 간격(epoch), L2 가중치 감쇠. epoch e(1부터)의 학습률은 `lr × lr_dc^(e // lr_dc_step)` | 0.007, 0.5, 3, 1e-5 (SR-GNN은 `SRGNN.yaml`의 0.015, 0.5, 3, 0.01) |
| `--batch_size` | 배치 크기 | 16 (SR-GNN은 `SRGNN.yaml`의 64) |
| `--hidden_size`, `--step` | 임베딩 크기, GNN 메시지 전달 횟수 | 80, 1 |
| `--hybrid` | 논문의 hybrid 세션 임베딩(attention 요약에 마지막 위치의 벡터를 이어 붙임). 없으면 nonhybrid(attention 요약만) | nonhybrid |
| `--topk` | Recall@K, MRR@K, NDCG@K의 K(여러 개) | 5 10 20 |
| `--num_layers`, `--dropout` | GRU4Rec의 GRU 층 수, 임베딩 dropout | 1, 0 |
| `--knn_lambda`, `--knn_alpha` | Item-KNN 유사도의 축소 항, 정규화 지수(0.5 = 코사인) | 50, 0.5 |
| `--output_dir`, `--exp_name` | 결과 폴더 `<output_dir>/<exp_name>/` | results, basic |
| `--cpu`, `--gpu N` | CPU로만 실행, N번 GPU로 실행(없으면 GPU가 있을 때 GPU) | |
| `--max_batches N` | 빠른 동작 확인용: epoch마다 배치 N개만 사용 | |
| `--config` | 설정 파일(`none`이면 코드 기본값만) | config/config.yaml |

## 성능 비교

시험 셋 514개의 결과(%)로, seed 0–9의 평균 ± 표준편차입니다. 모든 모델이 같은 방식(학습 세션의 10%를 검증 셋으로 떼어 epoch를 고르고, 시험 셋은 한 번만 평가)으로 학습·평가했고, 하이퍼파라미터도 같은 후보와 규칙으로 검증 셋에서 골랐습니다(`bash experiments.sh`, 자세한 내용은 [EXPERIMENTS.md](EXPERIMENTS.md)). 굵은 글씨가 가장 높은 값입니다.

| 지표 | SR-GNN | GRU4Rec | Item-KNN | BPR-MF |
|---|---|---|---|---|
| Recall@5 | **41.09 ± 1.14** | 35.18 ± 1.56 | 37.14 ± 0.68 | 39.12 ± 1.55 |
| Recall@10 | **54.53 ± 1.25** | 47.80 ± 1.84 | 45.45 ± 0.76 | 53.58 ± 0.57 |
| Recall@20 | **68.11 ± 1.27** | 60.60 ± 1.83 | 51.36 ± 0.48 | 66.28 ± 0.92 |
| MRR@5 | **23.79 ± 0.81** | 21.22 ± 1.04 | 23.07 ± 0.70 | 23.25 ± 0.95 |
| MRR@10 | **25.57 ± 0.80** | 22.90 ± 1.03 | 24.18 ± 0.68 | 25.17 ± 0.86 |
| MRR@20 | **26.52 ± 0.78** | 23.78 ± 0.95 | 24.59 ± 0.67 | 26.09 ± 0.87 |
| NDCG@5 | **28.08 ± 0.82** | 24.68 ± 1.08 | 26.57 ± 0.64 | 27.17 ± 1.00 |
| NDCG@10 | **32.42 ± 0.80** | 28.76 ± 1.10 | 29.27 ± 0.62 | 31.84 ± 0.72 |
| NDCG@20 | **35.85 ± 0.74** | 31.98 ± 0.85 | 30.76 ± 0.57 | 35.10 ± 0.73 |

- 비교 모델: GRU4Rec(RNN), Item-KNN(이웃 기반 협업 필터링), BPR-MF(행렬 분해 협업 필터링). 코드는 `models/`, 설정은 `config/models/`에 있습니다.

## 참고문헌

- Wu, Shu, et al. "Session-based recommendation with graph neural networks." Proceedings of the AAAI Conference on Artificial Intelligence. Vol. 33. No. 01. 2019.
- Hidasi, Balázs, et al. "Session-based recommendations with recurrent neural networks." ICLR 2016. (GRU4Rec, Item-KNN)
- Rendle, Steffen, et al. "BPR: Bayesian personalized ranking from implicit feedback." UAI 2009. (BPR-MF)
- 원 코드: [CRIPAC-DIG/SR-GNN pytorch_code](https://github.com/CRIPAC-DIG/SR-GNN/tree/e21cfa431f74c25ae6e4ae9261deefe11d1cb488/pytorch_code)
