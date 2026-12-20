"""Step 4: train the classifier and keep the epoch with the best validation accuracy.

Reads  data/dataset/ (from p2)
Writes checkpoints/best_mlp.pth
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import settings

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
# left arm, right arm, left leg, right leg (from the elbow or knee down)
LIMBS = [[13, 15, 17, 19, 21], [14, 16, 18, 20, 22], [25, 27, 29, 31], [26, 28, 30, 32]]


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionLSTM(nn.Module):
    """Experiment 4. Reads the 30 frames in order; the last hidden state goes to one Linear layer."""
    def __init__(self, input_size=99, hidden_size=64, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):  # x: (batch, 30, input_size)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


def load_model(num_classes):
    """Load checkpoints/best_mlp.pth for prediction. The model type and input size are read from the file."""
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if "lstm.weight_ih_l0" in state:
        model = ActionLSTM(input_size=state["lstm.weight_ih_l0"].shape[1], num_classes=num_classes)
    else:
        model = ActionMLP(input_size=state["network.1.weight"].shape[1], num_classes=num_classes)
    model.load_state_dict(state)
    return model.eval()


def shift_limbs(X, rng):
    """
    Experiment 7. X: (batch, 30, 99). Half of the sequences get 1 or 2 limbs moved.
    A limb keeps one random offset for all 30 frames: any direction, 0 to LIMB_SHIFT metres.
    """
    X = X.clone()
    for seq in X.view(len(X), -1, 33, 3):
        if torch.rand(1, generator=rng) < 0.5:
            count = int(torch.randint(1, 3, (1,), generator=rng))
            for i in torch.randperm(4, generator=rng)[:count]:
                direction = torch.randn(3, generator=rng)
                distance = settings.LIMB_SHIFT * torch.rand(1, generator=rng)
                seq[:, LIMBS[i]] += direction / direction.norm() * distance
    return X


def main():
    torch.manual_seed(settings.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    num_classes = len(np.unique(y_train))

    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    if settings.MODEL == "lstm":
        model = ActionLSTM(X_train.shape[2], num_classes=num_classes).to(device)
    else:
        model = ActionMLP(X_train[0].size, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Own generator, so the batch order is the same with and without LIMB_SHIFT.
    rng = torch.Generator().manual_seed(settings.SEED)
    best_val_acc = -1.0
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            if settings.LIMB_SHIFT:
                X = shift_limbs(X, rng)
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
