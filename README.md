# 벤치프레스 · 데드리프트 · 스쿼트 분류

운동 영상에서 MediaPipe로 3D 키포인트를 뽑고, 약 1초(30프레임)마다 어떤 운동인지 분류합니다.

## 1. 설치

**Python 3.11이 필요합니다.** 3.9에서는 설치되지 않습니다. 모든 명령은 이 README가 있는 폴더에서 실행합니다.

```
conda create -n final -c conda-forge --override-channels python=3.11
conda activate final
pip install -r requirements.txt
```

## 2. 실행 순서

영상은 얼굴과 촬영 위치가 들어 있어 올리지 않았습니다. 대신 영상 전체의 키포인트를 넣어 두었으니 **p1_3부터** 실행하면 됩니다.

| 순서 | 명령 | 하는 일 |
|---|---|---|
| - | `python scripts/p1_create_raw_keypoints.py` | 영상에서 키포인트를 뽑습니다. 영상이 있을 때만 실행합니다. |
| 1 | `python scripts/p1_3_prepare_segments.py` | 운동 구간만 남기고 약 30fps로 맞춥니다. |
| 2 | `python scripts/p2_create_dataset.py` | 영상 단위로 학습/검증을 나누고, 30프레임 시퀀스로 자릅니다. |
| 3 | `python scripts/p3_train_mlp.py` | **학습**합니다. 모델은 `checkpoints/best_mlp.pth`에 저장됩니다. |
| 4 | `python scripts/p4_predict.py` | **데모**입니다. 테스트 영상 하나를 예측합니다. |
| 5 | `python scripts/p5_evaluate.py` | 테스트 세 종류와 새 영상을 채점하고 `results/`에 저장합니다. |

- 학습된 모델이 들어 있어서 4번과 5번만 실행해도 됩니다.
- 높이 보정은 하지 않았습니다. 대신 p1_3에서 운동 구간을 자릅니다.
- 다른 컴퓨터에서 다시 학습하면 계산 오차 때문에 숫자가 조금 다를 수 있습니다.

### 데모

```
python scripts/p4_predict.py
python scripts/p4_predict.py data/test_keypoints/occluded/Squat/squat_02.npy
python scripts/p4_predict.py data/test_keypoints/basic/Deadlift/deadlift_01.npy --view
```

시퀀스마다 예측과 확률을 출력하고, 확률을 평균해 영상의 최종 답을 냅니다. `--view`를 붙이면 http://localhost:8080 에서 키포인트를 3D로 볼 수 있습니다. 끝낼 때는 Ctrl+C를 누릅니다.

## 3. 결과 요약

최종 모델은 실험 6입니다. 몸의 방향을 영상 전체에서 한 번 구해 같은 쪽으로 맞춘 뒤, 베이스라인과 같은 MLP로 분류합니다.

| 테스트 | 내용 | 시퀀스 accuracy | 영상 accuracy | 시드 3개 평균 ± 표준편차 (시퀀스) |
|---|---|---|---|---|
| 기본 (basic) | 직접 찍은 영상 13개 | 1.000 | 13 / 13 | 1.000 ± 0.000 |
| 가려진 영상 (occluded) | 직접 찍은 영상 6개. 원판이나 랙이 몸을 가림 | 0.739 | 5 / 6 | 0.820 ± 0.058 |
| 다른 각도 (angle) | 유튜브 영상 5개 | 0.988 | 5 / 5 | 0.983 ± 0.017 |

- 가운데 두 칸은 이 레포에 들어 있는 시드 42 모델의 점수입니다. 시드는 42, 0, 1을 썼습니다.
- 가려진 영상에서 틀린 시퀀스는 모두 스쿼트입니다.
- 실험 3, 5, 6은 테스트 점수를 먼저 보고 고른 방법입니다. 그래서 처음 보는 영상으로 한 번 더 확인했습니다(아래).

![실험 0~7의 accuracy](results/experiments.png)

### 새 영상으로 최종 확인

최종 모델을 정한 뒤, 전에 쓰지 않은 채널에서 유튜브 영상 17개를 골라 한 번만 채점했습니다. 새로 학습하지 않았습니다.

| 새 영상 | 베이스라인 (실험 0) | 최종 모델 (실험 6) | 이 레포의 모델 (시드 42) |
|---|---|---|---|
| 일반 영상 9개 (new_regular) | 0.691 ± 0.113 | **0.830 ± 0.011** | 0.818 |
| 가려진 영상 8개 (new_occluded) | 0.789 ± 0.120 | **0.890 ± 0.017** | 0.866 |

- 시퀀스 accuracy입니다. 가운데 두 칸은 시드 3개의 평균 ± 표준편차이고, 마지막 칸은 p5를 실행하면 나오는 점수입니다.
- 실험 3, 5, 7은 두 가지 모두 최종 모델보다 높았습니다. 실험 1은 일반 영상에서(0.877), 실험 2는 가려진 영상에서(0.914) 더 높았습니다.
- 그래서 방향을 영상 전체에서 구한 효과(실험 6)는 새 영상에서 확인되지 않았습니다. 확인된 것은 베이스라인보다 낫다는 것까지입니다. 이 점수로 모델을 다시 고르지는 않았습니다.
- 17개 중 4개는 MediaPipe가 운동하는 사람이 아니라 보조자를 따라갔습니다(1개는 앞부분만). 빼지 않고 모두 채점했습니다.

다른 실험을 다시 하려면 `scripts/settings.py`의 값을 바꾸고 p2, p3, p5를 차례로 실행합니다. 실험마다 쓸 값은 그 파일 위쪽에 적어 두었습니다. 실험 5는 실험 2와 3의 확률을 평균한 계산이라 코드에 넣지 않았습니다.

## 4. 폴더 구조

폴더 이름이 곧 라벨입니다(`Benchpress`, `Deadlift`, `Squat`).

```
checkpoints/    학습된 모델 (시드 42)
data/
  dataset/                 p2가 만든 시퀀스와 labels.json
  extra_keypoints/         밀리터리 프레스. 클래스가 아니며 실패 분석에만 사용
  extra_train_keypoints/   학습에만 더한 정면 스쿼트 5개
  frame_times/             남긴 프레임의 원래 시각
  full_keypoints/          영상 전체의 키포인트
  raw_keypoints/           학습/검증 영상의 운동 구간
  test_keypoints/          테스트 영상 (basic, occluded, angle)과 새 영상 (new_regular, new_occluded)
  segments.csv             영상마다 운동 시작·끝 시각, 반복 수, fps, 어디에 썼는지
  youtube_sources.csv      유튜브 영상 출처
results/        점수, 혼동 행렬, 시퀀스별 예측
scripts/        실행 코드, settings.py는 실험 설정
utils/          키포인트 3D 보기
```

## 5. 유튜브 영상 출처

영상은 올리지 않고 키포인트만 사용했습니다. 나머지 영상은 직접 찍었습니다.

| 파일 | 채널 | 주소 |
|---|---|---|
| benchpress_angle_01 | Christina Myers | [WNW3l2jOep0](https://www.youtube.com/watch?v=WNW3l2jOep0) |
| benchpress_angle_02 | NikkoJ | [0fcDPUdDHAI](https://www.youtube.com/watch?v=0fcDPUdDHAI) |
| deadlift_angle_01 | BajanusLoL | [GACn6pzZr4A](https://www.youtube.com/watch?v=GACn6pzZr4A) |
| squat_angle_01 | Fitness Pain Free | [4Wxhg0iF5SU](https://www.youtube.com/watch?v=4Wxhg0iF5SU) |
| squat_angle_02 | UWRFstrength | [g7UBGdeGDnI](https://www.youtube.com/watch?v=g7UBGdeGDnI) |
| benchpress_train_01 | Eric Cressey | [-OzF54dBnCA](https://www.youtube.com/watch?v=-OzF54dBnCA) |
| benchpress_train_02 | Okanagan Peak Performance | [FOQATcvWKPA](https://www.youtube.com/watch?v=FOQATcvWKPA) |
| benchpress_train_03 | Slayer Fitness | [oFU4QJl3oQU](https://www.youtube.com/watch?v=oFU4QJl3oQU) |
| benchpress_train_04 | Strengthblox Powerlifting | [cVQNEP4-_kE](https://www.youtube.com/watch?v=cVQNEP4-_kE) |
| benchpress_train_05 | Simon Paige | [5cS_nvR-Sf4](https://www.youtube.com/watch?v=5cS_nvR-Sf4) |
| benchpress_train_06 | Aaron Thompson | [xXFjNqroOQ0](https://www.youtube.com/watch?v=xXFjNqroOQ0) |
| deadlift_train_01 | Zane Geeting | [5P04qdapryc](https://www.youtube.com/watch?v=5P04qdapryc) |
| deadlift_train_02 | Dom The Fitness Dietitian | [GMVUfwqLtjM](https://www.youtube.com/watch?v=GMVUfwqLtjM) |
| deadlift_train_03 | BenchmarkStrength | [yUteTxc7D5o](https://www.youtube.com/watch?v=yUteTxc7D5o) |
| deadlift_train_04 | Jessica Klemke | [BUv-AWET-Lk](https://www.youtube.com/watch?v=BUv-AWET-Lk) |
| deadlift_train_05 | Mac Paine | [WTkk1DSnNuM](https://www.youtube.com/watch?v=WTkk1DSnNuM) |
| deadlift_train_06 | Simon Paige | [XugYBs19jLA](https://www.youtube.com/watch?v=XugYBs19jLA) |
| squat_train_01 | Humber Polytechnic High Performance Centre (HPC) | [Lk-or3aDaHM](https://www.youtube.com/watch?v=Lk-or3aDaHM) |
| squat_train_03 | Veselin Blazhev | [cX-MMerAU0c](https://www.youtube.com/watch?v=cX-MMerAU0c) |
| squat_train_05 | Mettle Athletics | [fAECMPVRWu8](https://www.youtube.com/watch?v=fAECMPVRWu8) |
| squat_train_06 | Zionsville Strength | [csnr3BUNJ5Q](https://www.youtube.com/watch?v=csnr3BUNJ5Q) |
| squat_front_01 | thenutritionacademy | [KCSYgpcZVPs](https://www.youtube.com/watch?v=KCSYgpcZVPs) |
| squat_front_02 | COESSCE | [7nFNOZfRQeI](https://www.youtube.com/watch?v=7nFNOZfRQeI) |
| squat_front_03 | MensGarage | [9PYbu_wdleU](https://www.youtube.com/watch?v=9PYbu_wdleU) |
| squat_front_05 | ArmoryHPFT | [JwDu9JlPD90](https://www.youtube.com/watch?v=JwDu9JlPD90) |
| squat_front_06 | Michael Smith | [qNjlhyadsNk](https://www.youtube.com/watch?v=qNjlhyadsNk) |
| usual_benchpress_01 | 이상지 | [DCPJ9Vh5tvw](https://www.youtube.com/watch?v=DCPJ9Vh5tvw) |
| usual_benchpress_02 | KIRILL SARYCHEV | [UjGfAgTtRRA](https://www.youtube.com/watch?v=UjGfAgTtRRA) |
| usual_benchpress_03 | ROKA-SSG | [2-stniViD58](https://www.youtube.com/watch?v=2-stniViD58) |
| usual_deadlift_01 | 에이톰 | [VbRVUCMtfRI](https://www.youtube.com/watch?v=VbRVUCMtfRI) |
| usual_deadlift_02 | Strength Asylum | [9oZT9VxojJs](https://www.youtube.com/watch?v=9oZT9VxojJs) |
| usual_deadlift_03 | sogood feel | [vgXwm9-Np18](https://www.youtube.com/watch?v=vgXwm9-Np18) |
| usual_squat_01 | koreafitness | [eZ1LEr5WwdA](https://www.youtube.com/watch?v=eZ1LEr5WwdA) |
| usual_squat_02 | Ashley Beaver (myactiveroots) | [GQMWmWW5J6Y](https://www.youtube.com/watch?v=GQMWmWW5J6Y) |
| usual_squat_03 | 깜부기쨉쨉이 | [cGvbb6tI8pw](https://www.youtube.com/watch?v=cGvbb6tI8pw) |
| occl_benchpress_01 | 두주먹 | [cqltzwrbScM](https://www.youtube.com/watch?v=cqltzwrbScM) |
| occl_benchpress_02 | 도욱 | [jXq8ycPmGX0](https://www.youtube.com/watch?v=jXq8ycPmGX0) |
| occl_deadlift_01 | daniel graham | [d7OKhoQZPc4](https://www.youtube.com/watch?v=d7OKhoQZPc4) |
| occl_deadlift_02 | 홈트렝스 | [K7ge9NKNYCY](https://www.youtube.com/watch?v=K7ge9NKNYCY) |
| occl_deadlift_03 | Jeremy Park, PhD | [917J5oOvcBM](https://www.youtube.com/watch?v=917J5oOvcBM) |
| occl_squat_01 | Bleu P | [ZxCqKJlCBas](https://www.youtube.com/watch?v=ZxCqKJlCBas) |
| occl_squat_02 | G&M Fitness | [f71yPu1FcpA](https://www.youtube.com/watch?v=f71yPu1FcpA) |
| occl_squat_03 | 김기웅PT이야기 | [_NkfvD7ufqg](https://www.youtube.com/watch?v=_NkfvD7ufqg) |
