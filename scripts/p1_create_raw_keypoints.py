"""Step 1 (needs the videos, which are not in this repository): video -> MediaPipe 3D keypoints.

Reads  data/raw_videos/<Class>/<name>.(MOV|mp4)
Writes data/full_keypoints/<Class>/<name>.npz   every frame of the whole video: frame, landmark, x, y, z, visibility
Existing .npz files are kept. The folder name is the label.
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "raw_videos"
OUT_DIR = ROOT / "data" / "full_keypoints"


def extract_3d_keypoints(video_path):
    """Return (frames found * 33, 6)."""
    pose_model = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # phone videos store their rotation separately

    rows = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])  # y is flipped so that up is +
        frame_idx += 1
    cap.release()
    return np.asarray(rows, dtype=np.float32)


def main():
    videos = sorted(p for p in VIDEO_DIR.glob("*/*") if p.suffix.lower() in (".mov", ".mp4"))
    if not videos:
        print(f"No videos in {VIDEO_DIR}. Start from p1_3: the keypoints are already in data/full_keypoints.")
    for path in videos:
        out_path = OUT_DIR / path.parent.name / f"{path.stem}.npz"
        if out_path.exists():
            print(f"Kept: {out_path.name}")
            continue
        data = extract_3d_keypoints(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, data=data)
        print(f"Saved: {out_path.name}")


if __name__ == "__main__":
    main()
