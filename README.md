# 타이어 시험생산 불량 예측

![tests](https://github.com/parkmyeonghun/tire-defect-prediction/actions/workflows/tests.yml/badge.svg)

| 대회 | 기간 | 팀 · 역할 |
|---|---|---|
| 한국타이어 KAIST·POSTECH·UNIST AI & 데이터사이언스 경진대회 | 2025.11 – 12 | 4인 팀 **PM** — 실험 계획, 데이터 탐색 리드, 도메인 기반 피처 설계, 앙상블·선택 기준 설계 |

> 원 작업은 위 기간에 진행했고, 공개용으로 코드와 문서를 정리해 2026.12에 올렸습니다.

시뮬레이션 데이터로 타이어 설계안의 시험생산 불량 여부를 예측하고, 후보 466개 중 생산할 설계안을 고르는 과제입니다.

## 문제 구조

| 항목 | 내용 |
|---|---|
| 데이터 | 학습 720개, 불량률 약 15% (소규모·불균형) |
| 입력 | 공정 파라미터 + 변형률(x)·응력(y)·압력(p) 곡선 각 256포인트 |
| Task 1 | 불량 확률 예측 |
| Task 2 | 양품 선택 시 +100원, 불량 선택 시 −2,000원 → 불량을 잘못 고르면 손해가 20배 |

## 핵심 의사결정

**1. 채택·폐기 기준을 먼저 정함**
아이디어마다 LightGBM·XGBoost 두 모델로 효과를 비교하고, 반복 교차검증 paired t-test에서 통계적으로 유의하게 좋아진 것만 채택했습니다.

**2. 의미가 주어지지 않은 곡선 데이터를 도메인 지식으로 해석**
선행 논문과 한국타이어 공개 자료로 타이어 제작 과정을 먼저 확인하고, 좌표 형태로만 주어진 데이터를 응력-변형률 곡선으로 재해석했습니다. 곡선에서 값이 급격히 튀는 구간(스파이크)의 위치와 크기는 기본 피처(`*_spike_pos`, `*_spike_mag`)로 만들어 모델에 반영했습니다. 곡선 스케일이 타이어 규격 중 편평비와 강한 상관(0.90)을 보인다는 것을 확인하고 정규화 공식을 다시 설계했습니다.

**3. 과제 전제를 기대이익으로 다시 계산**
"200개를 다 골라야 한다"는 전제를 기대이익으로 다시 계산해 보니, 불량 확률이 높은 후보는 고를수록 손해였습니다. 개수를 채우는 대신 손해가 나는 후보를 빼는 쪽으로 선택 전략을 수정했습니다.

**4. 데이터 누수 차단**
전체 데이터를 증강한 뒤 폴드를 나누면 평가에 정보가 새어 나간다는 것을 발견해, 폴드별 학습 데이터만 증강하도록 수정했습니다.

## 결과 (대회)

| 지표 | 개선 전 | 최종 |
|---|---|---|
| 불량 탐지율 (Recall) | 25% | **78%** (약 3.1배) |
| ROC-AUC | 0.724 | **0.835** |

<p align="center"><img src="assets/result_summary.png" width="560"></p>

## 코드 구성

```
src/
├── features.py        곡선 shape/scale·랜드마크·G 잔차·공정 파라미터 피처, 편평비 기반 스케일 정규화,
│                      교차곡선·진동분석 스타일 후보 피처
├── selection.py       폴드 평균 중요도 순위, K-sweep, 반복 교차검증 paired t-test
├── train_ensemble.py  학습 폴드 안에서만 BorderlineSMOTE, 5개 모델 Optuna 튜닝, OOF 가중 앙상블
├── decision.py        Task 2: 기대이익(100 − 2100·p) 기반 설계안 선택과 전략 비교
└── run_pipeline.py    전체 실행 진입점
notebooks/             피처 검증·앙상블 실험 노트북 (실행 결과 포함)
tests/                 피처 행렬·선택 전략 단위 테스트, 더미 데이터 생성기
```

```bash
pip install -r requirements.txt
python src/run_pipeline.py --train data/train.csv --k 20 --trials 40
pytest -q
```

## 실험 노트북

`notebooks/tire_feature_ensemble_experiments.ipynb`는 대회 종료 후(2026.08) 같은 데이터로 피처 설계와 모델 선택 과정을 다시 검증한 실험입니다. 실행 결과가 셀 출력에 남아 있습니다.

| 셀 | 실험 | 주요 결과 (5-Fold OOF) |
|---|---|---|
| 1–3 | 기본 스파이크 피처에 2차 미분 기반 sharpness 피처를 더한 실험, 폴드 평균 중요도, paired t-test | 추가한 sharpness 피처는 유의하게 **하락**(p<0.01) → 폐기, 기본 스파이크 피처(위치·크기)는 유지 |
| 4–5 | 교차곡선·진동분석 피처, 팀 GRU 임베딩 등 후보 192개 → K-sweep | 상위 20개 추가 시 XGBoost AUC +0.028 (p<0.001) → 채택 (최종 83개) |
| 6 | Optuna 튜닝 + 앙상블 가중치 최적화 | 앙상블 AUC 0.8125 (단순 평균 0.8019) |
| 7–8 | 모델 조합 전수 탐색, Isotonic 보정, F2 임곗값 | 조합별 AUC·F1·F2 비교표 |
| 9 | 불균형 처리 5종 비교 | BorderlineSMOTE 비율 최적화가 PR-AUC 최고(0.560) — 기본 설정 대비 유의차가 없어(p=0.73) 단순한 기본 설정 유지 |
| 11 | 곡선 스케일과 타이어 규격 상관 | 응력 곡선 스케일–편평비 상관 0.90 → 스케일 정규화 근거 (발표 자료용 히트맵) |

![feature k-sweep](assets/feature_ksweep.png)

![ensemble oof](assets/ensemble_oof.png)

모든 실험의 채택·폐기 근거(평균 차이, p-value)를 셀 출력으로 함께 남겼습니다.

## 데이터

대회 데이터(`train.csv`)는 규정상 포함하지 않았습니다. `tests/make_dummy_data.py`로 같은 컬럼 구조의 더미 데이터를 만들어 전체 파이프라인을 실행해 볼 수 있습니다.

## 기술 스택

Python · pandas · scikit-learn · XGBoost · LightGBM · CatBoost · Optuna · imbalanced-learn (BorderlineSMOTE)
