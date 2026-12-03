"""Evaluate the trained model on every file in data/test_keypoints/<class>/.

Saves results/confusion_matrix.png (rows = true class, columns = predicted class, counted per 30-frame window)
and prints the per-video prediction (window probabilities averaged, as in p4_predict.py).
"""
from pathlib import Path
import sys
import json
from importlib import import_module

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
p4 = import_module("p4_predict")  # reuse the model path, loader and windowing of p4

TEST_DIR = ROOT / "data" / "test_keypoints"
RESULT_DIR = ROOT / "results"


def main():
    with open(p4.LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = p4.ActionMLP(num_classes=len(labels))
    model.load_state_dict(torch.load(p4.MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    cm = np.zeros((len(names), len(names)), dtype=int)
    for class_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        true_id = labels[class_dir.name]
        for path in sorted(list(class_dir.glob("*.npy")) + list(class_dir.glob("*.npz"))):
            X = torch.from_numpy(p4.create_sequences(p4.load_raw_keypoints(path)))
            with torch.no_grad():
                prob = torch.softmax(model(X), dim=1)
            for pred in prob.argmax(dim=1).tolist():
                cm[true_id, pred] += 1
            print(f"{path.name}: true={class_dir.name}, video prediction={names[prob.mean(dim=0).argmax().item()]}")

    acc = np.trace(cm) / cm.sum()
    print(f"Window accuracy: {acc:.3f} ({np.trace(cm)}/{cm.sum()})")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"Test windows, accuracy {acc:.3f}")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)
    print(f"Saved: {RESULT_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
