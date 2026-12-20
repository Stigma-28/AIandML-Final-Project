"""Step 3: split the training videos into train / validation and cut them into sequences of 30 frames.

Reads  data/raw_keypoints/<Class>/*.npy, data/extra_train_keypoints/<Class>/*.npy (folder name = label)
Writes data/dataset/X_train.npy, y_train.npy, X_val.npy, y_val.npy, labels.json
"""
from pathlib import Path
import json

import numpy as np

import settings

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
EXTRA_TRAIN_DIR = ROOT / "data" / "extra_train_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
LEFT_HIP, RIGHT_HIP = 23, 24


def align_direction(motion):
    """
    motion: (T, 33, 3), y is up
    Turn all frames by one angle around the vertical axis so that the mean
    right-hip -> left-hip line points to +x. Heights stay the same.
    """
    hip = (motion[:, LEFT_HIP] - motion[:, RIGHT_HIP]).mean(axis=0)
    angle = np.arctan2(hip[2], hip[0])
    cos, sin = np.cos(angle), np.sin(angle)
    out = motion.copy()
    out[..., 0] = cos * motion[..., 0] + sin * motion[..., 2]
    out[..., 2] = -sin * motion[..., 0] + cos * motion[..., 2]
    return out


def create_sequences(motion):
    """
    motion: (T, 33, 3), the exercise segment of one video
    return: (N, 30, 99), or (N, 30, 33) with HEIGHT_ONLY
    p4 and p5 use this function too, so training and test get the same input.
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    if settings.ALIGN == "video":
        motion = align_direction(motion)

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        if settings.ALIGN == "sequence":
            clip = align_direction(clip)
        sequences.append(clip[..., 1] if settings.HEIGHT_ONLY else clip.reshape(SEQ_LENGTH, 99))

    return np.asarray(sequences, dtype=np.float32)


def split_video_paths(paths, rng):
    """Split by video, not by individual sequence."""
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos for train/validation splitting.")

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(settings.SEED)

    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {class_dir.name: i for i, class_dir in enumerate(class_dirs)}
    X = {"train": [], "val": []}
    y = {"train": [], "val": []}

    for class_dir in class_dirs:
        train_paths, val_paths = split_video_paths(sorted(class_dir.glob("*.npy")), rng)
        if settings.EXTRA_TRAIN:  # added after the split, so the validation videos stay the same
            train_paths += sorted((EXTRA_TRAIN_DIR / class_dir.name).glob("*.npy"))

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [("train", train_paths), ("val", val_paths)]:
            for path in selected_paths:
                sequences = create_sequences(np.load(path))
                if not len(sequences):
                    print(f"  Skipped (too short): {path.name}")
                    continue
                X[split].append(sequences)
                y[split] += [labels[class_dir.name]] * len(sequences)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\nDataset created successfully!")
    for split in ("train", "val"):
        X_split = np.concatenate(X[split])
        np.save(OUTPUT_DIR / f"X_{split}.npy", X_split)
        np.save(OUTPUT_DIR / f"y_{split}.npy", np.asarray(y[split], dtype=np.int64))
        print(f"X_{split}:", X_split.shape)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
