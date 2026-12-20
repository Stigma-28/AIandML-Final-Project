"""Step 6: score the trained model on the test videos, which were not used for training or validation.

  basic     my own videos from the angles that were also trained
  occluded  my own videos where the bar, plates or rack hide the body
  angle     YouTube videos from other angles
  new_regular, new_occluded  YouTube videos chosen after the final model was fixed

Reads  checkpoints/best_mlp.pth, data/dataset/labels.json, data/test_keypoints/, data/extra_keypoints/, data/frame_times/
Writes results/summary.csv                    accuracy per test set, by sequence and by video
       results/confusion_<test>.png           confusion matrices, by sequence and by video
       results/sequence_predictions.csv       every sequence: time in the original video, prediction, confidence
       results/video_predictions.csv          every video: mean probability of each class and the final answer
       results/militarypress_predictions.csv  military press is not a class; shows what the model calls it
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p2_create_dataset import create_sequences, STRIDE, SEQ_LENGTH
from p3_train_mlp import load_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results"
TEST_SETS = ["basic", "occluded", "angle", "new_regular", "new_occluded"]


def confusion(true, pred, n):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(true, pred):
        m[t, p] += 1
    return m


def draw(ax, m, names, title):
    ax.imshow(m, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{title}\n{np.trace(m)}/{m.sum()} correct (accuracy {np.trace(m) / m.sum():.3f})")


def write_csv(name, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(DATA / "dataset" / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)
    model = load_model(len(names))

    def predict(path):
        """Return the probabilities (sequences, classes) and the time of every frame of one video."""
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(create_sequences(np.load(path)))), dim=1).numpy()
        return probs, np.load(DATA / "frame_times" / path.name)

    summary, seq_rows, vid_rows = [], [], []
    for test in TEST_SETS:
        seq_true, seq_pred, vid_true, vid_pred = [], [], [], []
        for label, cls in enumerate(names):
            for path in sorted((DATA / "test_keypoints" / test / cls).glob("*.npy")):
                probs, times = predict(path)
                pred, mean = probs.argmax(axis=1), probs.mean(axis=0)
                for k, p in enumerate(pred):
                    seq_rows.append({"test": test, "video": path.stem, "true": cls, "sequence": k,
                                     "start_sec": round(float(times[k * STRIDE]), 2),
                                     "end_sec": round(float(times[k * STRIDE + SEQ_LENGTH - 1]), 2),
                                     "predicted": names[p], "confidence": round(float(probs[k, p]), 3)})
                vid_rows.append({"test": test, "video": path.stem, "true": cls, "sequences": len(pred),
                                 "sequences_correct": int((pred == label).sum()),
                                 **{f"p_{n}": round(float(v), 3) for n, v in zip(names, mean)},
                                 "predicted": names[mean.argmax()]})
                seq_true += [label] * len(pred)
                seq_pred += list(pred)
                vid_true.append(label)
                vid_pred.append(int(mean.argmax()))

        m_seq, m_vid = confusion(seq_true, seq_pred, len(names)), confusion(vid_true, vid_pred, len(names))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        draw(axes[0], m_seq, names, f"{test} test, by sequence (about 1 s)")
        draw(axes[1], m_vid, names, f"{test} test, by video")
        fig.tight_layout()
        fig.savefig(OUT / f"confusion_{test}.png", dpi=110)
        plt.close(fig)
        summary.append({"test": test, "videos": len(vid_true), "sequences": len(seq_true),
                        "sequence_accuracy": round(np.trace(m_seq) / m_seq.sum(), 4),
                        "video_accuracy": round(np.trace(m_vid) / m_vid.sum(), 4)})
        print(summary[-1])

    extra_rows = []
    for path in sorted((DATA / "extra_keypoints").glob("*/*.npy")):
        probs, _ = predict(path)
        counts = np.bincount(probs.argmax(axis=1), minlength=len(names))
        extra_rows.append({"video": path.stem, "sequences": len(probs), "predicted": names[probs.mean(axis=0).argmax()],
                           **{f"sequences_{n}": int(c) for n, c in zip(names, counts)},
                           "mean_confidence": round(float(probs.max(axis=1).mean()), 3)})

    write_csv("summary.csv", summary)
    write_csv("sequence_predictions.csv", seq_rows)
    write_csv("video_predictions.csv", vid_rows)
    write_csv("militarypress_predictions.csv", extra_rows)
    print("Saved to results/")


if __name__ == "__main__":
    main()
