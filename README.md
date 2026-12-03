# Classifier (Benchpress / Deadlift / Squat)

## Environment
Python 3.11

pip install -r final_project_github/requirements.txt

## Pipeline
Run inside `final_project_github/`.
1. python scripts/p1_create_raw_keypoints.py
2. python scripts/p1_2_post_processing.py
   (then move `data/processed/<name>_target.npy` into `data/raw_keypoints/<Class>/` for training or `data/test_keypoints/<Class>/` for test)
3. python scripts/p2_create_dataset.py
4. python scripts/p3_train_mlp.py
5. python scripts/p4_predict.py
6. python scripts/p5_evaluate.py

## Results
Validation accuracy: 0.946 (best epoch) / Test accuracy: 0.984 (322 windows from 3 held-out videos) / Confusion matrix: results/confusion_matrix.png

## Note
Raw videos are not included (personal information). To rerun step 1, put the videos in `data/raw_videos/<Class>/*.MOV`.
Test videos are one per class (benchpress_06, deadlift_06, squat_07), recorded on the same day as the training videos.
