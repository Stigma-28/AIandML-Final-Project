"""Step 5: predict the exercise in one test video.

Usage  python scripts/p4_predict.py                      uses INPUT_PATH below
       python scripts/p4_predict.py <path to .npy>       another test video
       python scripts/p4_predict.py <path to .npy> --view   also shows the keypoints in 3D (http://localhost:8080, Ctrl+C to stop)
Prints the prediction of every sequence (about 1 second) and the final answer for the video,
which is the class with the highest mean probability over all sequences.
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from p2_create_dataset import create_sequences, SEQ_LENGTH, STRIDE
from p3_train_mlp import load_model

# Change this to the keypoint file you want to test
INPUT_PATH = ROOT / "data" / "test_keypoints" / "basic" / "Squat" / "squat_01.npy"


def main():
    args = [a for a in sys.argv[1:] if a != "--view"]
    path = Path(args[0]) if args else INPUT_PATH
    motion = np.load(path)

    with open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)

    # With ALIGN = "video" the direction is found once from the whole video inside create_sequences.
    sequences = create_sequences(motion)
    if not len(sequences):
        raise ValueError(f"Video is shorter than {SEQ_LENGTH} frames.")

    with torch.no_grad():
        probabilities = torch.softmax(load_model(len(names))(torch.from_numpy(sequences)), dim=1).numpy()

    times_path = ROOT / "data" / "frame_times" / path.name
    times = np.load(times_path) if times_path.exists() else np.arange(len(motion)) / 30

    print(f"Input: {path.name}  ({len(motion)} frames, {len(sequences)} sequences)\n")
    print("   time (s)     " + "".join(f"{n:>12s}" for n in names) + "   prediction")
    for k, p in enumerate(probabilities):
        start, end = times[k * STRIDE], times[k * STRIDE + SEQ_LENGTH - 1]
        print(f"{start:6.2f} -{end:6.2f}  " + "".join(f"{v:12.3f}" for v in p) + f"   {names[p.argmax()]}")

    mean = probabilities.mean(axis=0)
    print("\nMean probability " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, mean)))
    print(f"Predicted exercise: {names[mean.argmax()]}")
    if path.parent.name in labels:
        print(f"True label (folder name): {path.parent.name}")

    if "--view" in sys.argv:
        from utils.viser_test import PoseViser
        PoseViser(fps=30).play_sequence(motion)


if __name__ == "__main__":
    main()
