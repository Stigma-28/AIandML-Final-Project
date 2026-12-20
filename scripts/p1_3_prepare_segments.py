"""Step 2: keep only the exercise segment of every video and bring all videos to about 30 frames per second.

Reads  data/segments.csv                          class, name, split, start_sec, end_sec, fps of every video
       data/full_keypoints/<Class>/<name>.npz     keypoints of the whole video (from p1)
Writes data/raw_keypoints/<Class>/<name>.npy      training videos, p2 splits them into train / validation
       data/extra_train_keypoints/<Class>/        videos added to the training side only
       data/test_keypoints/<test>/<Class>/        test videos: basic, occluded, angle, new_regular, new_occluded
       data/extra_keypoints/<Class>/              military press, not a class (failure analysis only)
       data/frame_times/<name>.npy                time (s) of every kept frame in the original video

Rules
- The segment starts just before the first repetition moves and ends just after the last one.
- Videos above 45 fps keep every other frame, so one sequence of 30 frames is about 1 second.
- Frames where MediaPipe found no person are dropped.
"""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
HIGH_FPS = 45
FOLDERS = {
    "train": "raw_keypoints",
    "extra_train": "extra_train_keypoints",
    "basic": "test_keypoints/basic",
    "occluded": "test_keypoints/occluded",
    "angle": "test_keypoints/angle",
    "new_regular": "test_keypoints/new_regular",
    "new_occluded": "test_keypoints/new_occluded",
    "extra": "extra_keypoints",
}


def load_with_frames(npz_path):
    """Return (frame indices, (T, 33, 3)) of the frames where a person was found."""
    data = np.load(npz_path)["data"]
    frames = data[:, 0].astype(int)
    landmarks = data[:, 1].astype(int)
    idx = np.unique(frames)
    motion = np.zeros((len(idx), 33, 3), dtype=np.float32)
    motion[np.searchsorted(idx, frames), landmarks] = data[:, 2:5]
    return idx, motion


def main():
    with open(DATA / "segments.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    (DATA / "frame_times").mkdir(parents=True, exist_ok=True)
    for r in rows:
        idx, motion = load_with_frames(DATA / "full_keypoints" / r["class"] / f"{r['name']}.npz")
        fps = float(r["fps"])
        times = idx / fps
        keep = idx % (2 if fps > HIGH_FPS else 1) == 0
        if r["start_sec"]:
            keep &= (times >= float(r["start_sec"])) & (times <= float(r["end_sec"]))

        out_dir = DATA / FOLDERS[r["split"]] / r["class"]
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"{r['name']}.npy", motion[keep])
        np.save(DATA / "frame_times" / f"{r['name']}.npy", times[keep])
        print(f"{r['split']:12s} {r['class']:14s} {r['name']:22s} frames {keep.sum()}")
    print(len(rows), "videos prepared")


if __name__ == "__main__":
    main()
