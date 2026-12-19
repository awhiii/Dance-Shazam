# Dance Shazam: 소리 없이 춤만 보고 챌린지 곡 맞히기

AI & Machine Learning 기말 프로젝트 (Video-based Human Action Recognition).
영상에서 뽑은 관절 좌표(키포인트)만으로 어떤 댄스 챌린지인지 분류한다.

| 번호 | 클래스 | 정의 |
|---|---|---|
| C0 | `neon` | NEON 챌린지 안무를 추는 구간 |
| C1 | `redred` | REDRED 챌린지 안무를 추는 구간 |
| C2 | `bad` | BAD 챌린지 안무를 추는 구간 |
| C3 | `other` | 위 세 곡이 아닌 다른 댄스 챌린지 |

- 입력: 1초(30프레임) 구간의 관절 좌표 → 출력: 네 종류 중 하나 (확신이 낮으면 `UNKNOWN`)
- 데이터: 유튜브 쇼츠 영상 24개 (종류당 6개, 전부 다른 사람). 종류마다 학습 4 / 검증 1 / 시험 1
- 원본 영상과 데모 영상은 올리지 않았다. 영상에서 뽑은 키포인트(`data/*_keypoints`)만 있다.

---

## 1. 환경과 설치

- Python 3.10 ~ 3.12 (검증: Python 3.12.3, CPU). Python 3.13 은 mediapipe 0.10.21 을 설치할 수 없다.
- 검증한 버전: mediapipe 0.10.21, torch 2.15.0, numpy 1.26.4, opencv-contrib-python 4.11.0, pandas 3.0.6, matplotlib 3.11.2

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

설치 확인 (영상·데이터 없이 2~3분, 가짜 막대 인형 데이터로 전 단계를 임시 폴더 `_smoke_tmp/` 에서 실행):

```bash
python tests/smoke_test.py
```

## 2. 재실행 순서

레포에는 원본 영상이 없고 키포인트만 있다. 그래서 재현은 **p1_2 부터** 시작하면 된다 (p0, p1 은 건너뜀).

| 순서 | 명령 | 하는 일 | 원본 영상 |
|---|---|---|---|
| p0 | `python scripts/p0_split_videos.py --test 1 --val 1` | 영상을 학습 / 검증 / 시험으로 나눔 (시드 42 무작위). 결과는 `data/sources.csv` 에 이미 적혀 있음 | 불필요 |
| p1 | `python scripts/p1_create_raw_keypoints.py` | 영상 → 키포인트(전신 33 + 양손 42), 30fps 통일 | 필요 |
| p1_2 | `python scripts/p1_2_check_keypoints.py` | 인식률 표, 뼈대 미리보기, 뼈대가 이상한 구간 검사 | 불필요 |
| p2 | `python scripts/p2_create_dataset.py` | 춤 구간만 1초 윈도우로 자름, 좌우 반전본 생성, 시험 영상은 별도 파일 | 불필요 |
| p1_3 | `python scripts/p1_3_motion_profile.py` | 종류마다 어느 부위가 많이 움직이는지 | 불필요 |
| p1_4 | `python scripts/p1_4_compare_videos.py` | 같은 종류 영상끼리 자세 비교 (좌우 반전·다른 구간 찾기) | 불필요 |
| p3 | `python scripts/p3_train.py --exp baseline` | 베이스라인 학습 | 불필요 |
| p3_2 | `python scripts/p3_2_run_experiments.py` | 실험 14개 전체 (영상 단위 5겹 교차검증, 시드 3개). CPU 로 약 40분 | 불필요 |
| p3_3 | `python scripts/p3_3_compare.py --before A --after B` | 두 실험의 혼동 행렬을 나란히 비교 | 불필요 |
| p3_2 | `python scripts/p3_2_run_experiments.py --set-final E11_upright` | 최종 설정과 '모름' 기준을 `configs/final.json` 에 기록 | 불필요 |
| p3 | `python scripts/p3_train.py --exp final` (그리고 `--exp final_hands`) | 최종 모델, 손 입력만 다른 비교용 모델 학습 | 불필요 |
| p4_2 | `python scripts/p4_2_evaluate_test.py` | 시험 영상 평가: 혼동 행렬, 시간표, 틀린 구간 목록 | 불필요 |
| p4 | `python scripts/p4_predict.py --input ...` | 키포인트 파일 하나 예측 (아래 4번) | 불필요 |
| p4_3 | `python scripts/p4_3_make_demo.py` | 데모 영상 생성 (영상 위에 예측 표시) | 필요 |

실험 일부만 돌리려면 `--exps E0_baseline,E2_mirror` 처럼 이름을 준다. 표만 다시 만들려면 `--tables-only`.

## 3. 학습 명령

```bash
python scripts/p2_create_dataset.py

python scripts/p3_train.py --exp baseline        # 제공 베이스라인 MLP (전신 33관절 원본 좌표)
python scripts/p3_train.py --exp final           # 최종 모델 (configs/final.json 에 적힌 실험)
python scripts/p3_train.py --exp final_hands     # 최종 모델에 손 입력만 더한 비교용 모델

python scripts/p3_2_run_experiments.py           # (선택) 보고서의 실험 표 전체 재현
python scripts/p4_2_evaluate_test.py             # 시험 영상 평가
```

학습 설정은 제공 베이스라인 코드와 같다: CrossEntropyLoss, Adam(lr=0.001), batch 16, 30 epoch,
검증 정확도가 가장 높은 epoch 의 가중치를 `checkpoints/<이름>.pth` 로 저장.
난수 시드와 CPU 스레드 수(1개)를 고정했다. 컴퓨터가 다르면 소수점 아래가 조금 다를 수 있다.

## 4. 데모 실행 방법

원본 영상 없이 (레포만으로) 확인:

```bash
# 1초 윈도우별 예측과 영상 전체 예측을 출력
python scripts/p4_predict.py --input data/test_keypoints/neon/neon_04.npz

# 뼈대 애니메이션 위에 예측을 표시한 mp4 생성
python scripts/p4_predict.py --input data/test_keypoints/neon/neon_04.npz --true neon --render demo/skeleton_demo.mp4
```

원본 영상이 있을 때 (제출한 데모 영상을 만든 방법):

```bash
python scripts/p4_3_make_demo.py        # data/raw_videos 의 시험 영상 전체 → demo/demo.mp4
```

화면 오른쪽에 `직전 1초에 대한 예측`, 확신도, 클래스별 확률 막대, 정답과의 비교(CORRECT / WRONG / UNKNOWN),
손 추적 상태가 표시된다. 최고 확률이 기준보다 낮으면 `UNKNOWN`(모름)으로 답한다.

## 5. 결과 요약

### 교차검증 (학습+검증 영상 20개, 사람 단위 5겹 × 시드 3개, 1초 구간 단위 정확도. 찍으면 25%)

| 실험 | 바꾼 것 (부모) | 입력 D | 검증 정확도 | 영상 단위 | Train-Val 차 | NEON | REDRED | BAD | OTHER |
|---|---|---|---|---|---|---|---|---|---|
| E0_baseline | 제공 베이스라인 MLP + 전신 33관절 원본 좌표 (-) | 99 | 36.9% ± 0.5% | 38.3% | +62.1% | 44% | 35% | 43% | 16% |
| E1_norm | 전신 정규화(위치·크기·방향) 추가 (E0_baseline) | 99 | 33.5% ± 1.5% | 28.3% | +64.4% | 41% | 34% | 40% | 9% |
| E2_mirror | 좌우 반전 증강 추가 (E0_baseline) | 99 | 43.9% ± 0.3% | 56.7% | +54.2% | 53% | 39% | 50% | 25% |
| E3_hands | 양손 42관절 추가 (계획서의 핵심 비교) (E2_mirror) | 227 | 35.7% ± 0.9% | 41.7% | +64.3% | 32% | 32% | 48% | 23% |
| E4_vel | 전신 속도 특징 추가 (E2_mirror) | 198 | 35.6% ± 0.5% | 43.3% | +64.4% | 26% | 31% | 48% | 33% |
| E5_speed | 속도 변경 증강(0.8배, 1.25배) 추가 (E2_mirror) | 99 | 42.1% ± 0.7% | 51.7% | +56.9% | 45% | 46% | 51% | 15% |
| E6_dropout | MLP 에 드롭아웃 0.3 추가 (E2_mirror) | 99 | 37.9% ± 1.6% | 45.0% | +38.4% | 39% | 36% | 50% | 14% |
| E7_gru | MLP 를 GRU 로 교체 (E2_mirror) | 99 | 41.4% ± 0.2% | 48.3% | +49.2% | 46% | 38% | 51% | 20% |
| E8_cnn | MLP 를 시간축 1D-CNN 으로 교체 (E2_mirror) | 99 | 47.0% ± 1.1% | 66.7% | +44.9% | 55% | 51% | 53% | 17% |
| E9_cnn_hands | CNN 에 양손 42관절 추가 (E8_cnn) | 227 | 48.2% ± 0.9% | 70.0% | +50.2% | 41% | 48% | 57% | 43% |
| E10_cnn_vel | CNN 에 전신 속도 특징 추가 (E8_cnn) | 198 | 50.9% ± 0.6% | 70.0% | +48.7% | 46% | 54% | 65% | 27% |
| E11_upright | 영상별 카메라 기울기 보정 추가 (E10_cnn_vel) | 198 | 52.7% ± 0.5% | 68.3% | +46.8% | 48% | 52% | 69% | 27% |
| E12_upright_hands | 최종 설정에 양손 42관절 추가 (E11_upright) | 326 | 49.3% ± 0.4% | 71.7% | +49.5% | 37% | 52% | 63% | 37% |
| X1_norm_mirror | 반전 증강 위에 전신 정규화 추가 (E2_mirror) | 99 | 39.7% ± 0.8% | 40.0% | +58.1% | 50% | 32% | 51% | 14% |

- 채택한 길: `E0_baseline` 36.9% → `E2_mirror` 43.9% → `E8_cnn` 47.0% → `E10_cnn_vel` 50.9% → `E11_upright` 52.7% (최종)
- 정규화(`E1`), 손 추가(`E3`, `E9`, `E12`), 속도 변형 증강(`E5`), 드롭아웃(`E6`), GRU(`E7`)는 도움이 되지 않았다.
- 속도 특징은 MLP 에서는 떨어지고(`E4`) CNN 에서는 올랐다(`E10`).
- 그래프: `results/experiments.png`, 실험별 혼동 행렬·학습 곡선: `results/experiments/<실험>/`, 전후 비교: `results/compare/`

### 시험 영상 4개 (종류당 1개, 1초 구간 200개. 모든 설정을 정한 뒤 평가)

| 모델 | 윈도우 정확도 | 영상 단위 | macro-F1 | NEON | REDRED | BAD | OTHER | 모름 적용: 정답/모름/오답 |
|---|---|---|---|---|---|---|---|---|
| baseline | 39.0% | 50.0% | 0.351 | 45% | 22% | 63% | 9% | 1/1/2 |
| final | 45.5% | 50.0% | 0.377 | 34% | 43% | 81% | 2% | 2/0/2 |
| final_hands | 52.0% | 50.0% | 0.458 | 36% | 73% | 78% | 9% | 2/1/1 |

- '모름' 기준: 구간용 0.9, 영상용 0.4 (교차검증 예측으로 정함)
- 시험 영상이 종류당 1개뿐이라 이 숫자는 흔들림이 크다. 모델끼리의 비교는 위 교차검증을 기준으로 했다.
- 영상별 결과와 시간표: `results/test/final_videos.csv`, `results/test/final_timeline.png`

### 데이터를 점검하며 찾은 것

- 같은 곡인데 좌우가 반대인 영상이 섞여 있다. NEON 은 서로 다른 구간 두 종류가 섞여 있다 (`results/video_pairs.png`).
- 손 인식률은 종류별 평균 36~62% 로 낮다 (`results/hand_detection.png`, `results/data_quality.csv`).
- 뼈대가 엉뚱한 곳에 붙거나 발이 화면 밖으로 나간 구간은 잘라 냈다 (`data/sources.csv` 의 `start_sec`, `end_sec`, `note`).

## 6. 데이터

- 영상 목록: `data/sources.csv` (영상별 라벨, 분할, 출연자, 원본 파일 이름, 사용 구간, 장소, 잘라 낸 이유). 출처는 모두 YouTube Shorts.
- 학습·검증 키포인트: `data/raw_keypoints/<클래스>/<video_id>.npz`
- 시험 키포인트: `data/test_keypoints/<클래스>/<video_id>.npz` (학습·실험 코드는 이 폴더를 읽지 않는다)
- 라벨 규칙과 애매한 경우의 처리: `data/README.md`

분할 규칙
- 시험·검증 영상은 직접 고르지 않고 출연자 단위로 무작위(시드 42)로 뽑았다 (`p0_split_videos.py`).
- 한 출연자는 학습 / 검증 / 시험 중 한 곳에만 들어간다. `p2` 가 `sources.csv` 를 읽을 때 검사하고, 어기면 멈춘다.
- 좌우 반전으로 만든 변형본은 원본 영상과 같은 번호를 가지므로 다른 분할로 섞이지 않는다.
- 시험 영상은 학습에도, 실험 중 설정 선택에도 쓰지 않았다.

키포인트 파일(.npz) 내용: `pose_world (T,33,3)` 전신 3D 좌표(m, 골반 중심), `pose_img (T,33,3)` 화면 좌표,
`lhand_img / rhand_img (T,21,3)` 양손 화면 좌표, `pose_ok / lhand_ok / rhand_ok (T,)` 검출 여부, `fps=30`.
파일에는 영상 전체가 들어 있고, 춤 구간만 쓰는 일은 `p2` 가 `sources.csv` 의 `start_sec ~ end_sec` 로 한다.

## 7. 입력과 모델

- 윈도우: 30프레임(1초), 간격 15프레임(0.5초) → 입력 텐서 `(N, 30, D)`
- D = 99 (전신 33관절 × 3) + 99 (전신 속도, 선택) + 128 (양손 42관절 × 3 + 손 검출 표시 2, 선택)
- 최종 모델: 시간축 1D-CNN, D = 198 (좌표 + 속도), 좌우 반전 증강, 영상별 카메라 기울기 보정
- 모델: `shazam/models.py` (베이스라인 MLP, 시간축 1D-CNN, GRU), 실험 목록: `shazam/experiments.py`

## 8. 폴더 구조

```
configs/final.json      최종 모델로 고른 실험 이름과 '모름' 기준(구간용, 영상용)
data/                   sources.csv, 키포인트 (원본 영상은 올리지 않음)
scripts/                p0 ~ p4 실행 스크립트
shazam/                 공용 코드 (features, models, training, plots, viz ...)
checkpoints/            학습된 모델 (.pth)
results/                실험 표, 혼동 행렬, 학습 곡선, 데이터 점검 결과
tests/                  설치 확인용 smoke test (가짜 데이터)
```
