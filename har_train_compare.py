import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

DATA_ROOT = "/Users/tanishahuja/Downloads/human+activity+recognition+using+smartphones/UCI HAR Dataset"
OUT_DIR = "/Users/tanishahuja/Downloads/human+activity+recognition+using+smartphones/results"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 8
LR = 1e-3
VAL_FRAC = 0.1
DROPOUT = 0.4

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else ("mps" if torch.backends.mps.is_available() else "cpu"))
print(f"[info] device: {DEVICE}")

CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
ACTIVITIES = ["WALKING", "WALK_UP", "WALK_DOWN", "SITTING", "STANDING", "LAYING"]


def load_signals(split):
    arrs = []
    for ch in CHANNELS:
        path = os.path.join(DATA_ROOT, split, "Inertial Signals", f"{ch}_{split}.txt")
        arrs.append(pd.read_csv(path, sep=r"\s+", header=None).values)
    X = np.stack(arrs, axis=-1).astype(np.float32)
    y = pd.read_csv(os.path.join(DATA_ROOT, split, f"y_{split}.txt"),
                    sep=r"\s+", header=None).values.ravel() - 1
    return X, y.astype(np.int64)


print("[info] loading data...")
X_train_full, y_train_full = load_signals("train")
X_test, y_test = load_signals("test")
print(f"  train: {X_train_full.shape}  test: {X_test.shape}")

mean = X_train_full.mean(axis=(0, 1), keepdims=True)
std = X_train_full.std(axis=(0, 1), keepdims=True) + 1e-8
X_train_full = (X_train_full - mean) / std
X_test = (X_test - mean) / std

X_train_full_t = torch.from_numpy(X_train_full)
y_train_full_t = torch.from_numpy(y_train_full)
X_test_t = torch.from_numpy(X_test)
y_test_t = torch.from_numpy(y_test)

full_ds = TensorDataset(X_train_full_t, y_train_full_t)
n_val = int(len(full_ds) * VAL_FRAC)
n_train = len(full_ds) - n_val
gen = torch.Generator().manual_seed(SEED)
train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=gen)
test_ds = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH)
test_loader = DataLoader(test_ds, batch_size=BATCH)

INPUT_DIM = 9
TIMESTEPS = 128
N_CLASSES = 6


class RNNModel(nn.Module):
    def __init__(self, hidden=64, layers=2, dropout=DROPOUT):
        super().__init__()
        self.rnn = nn.RNN(INPUT_DIM, hidden, num_layers=layers,
                          batch_first=True, dropout=dropout, nonlinearity="tanh")
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(self.drop(out[:, -1]))


class LSTMModel(nn.Module):
    def __init__(self, hidden=64, layers=2, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(INPUT_DIM, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1]))


class GRUModel(nn.Module):
    def __init__(self, hidden=64, layers=2, dropout=DROPOUT):
        super().__init__()
        self.gru = nn.GRU(INPUT_DIM, hidden, num_layers=layers,
                          batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(self.drop(out[:, -1]))


class CNN1D(nn.Module):
    def __init__(self, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(INPUT_DIM, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, N_CLASSES),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


class CNNLSTM(nn.Module):
    def __init__(self, hidden=64, dropout=DROPOUT):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(INPUT_DIM, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(64, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):
        z = self.cnn(x.transpose(1, 2))
        z = z.transpose(1, 2)
        out, _ = self.lstm(z)
        return self.fc(self.drop(out[:, -1]))


MODELS = {
    "SimpleRNN": RNNModel,
    "LSTM":      LSTMModel,
    "GRU":       GRUModel,
    "1D-CNN":    CNN1D,
    "CNN-LSTM":  CNNLSTM,
}


def epoch_pass(model, loader, criterion, optimizer=None):
    train_mode = optimizer is not None
    model.train(train_mode)
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        with torch.set_grad_enabled(train_mode):
            logits = model(xb)
            loss = criterion(logits, yb)
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        loss_sum += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return loss_sum / total, correct / total


def train_one(name, model_cls):
    print(f"\n========== {name} ==========")
    model = model_cls().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params:,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = float("inf"); best_state = None; bad = 0
    t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        tl, ta = epoch_pass(model, train_loader, criterion, optimizer)
        vl, va = epoch_pass(model, val_loader, criterion)
        history["train_loss"].append(tl); history["train_acc"].append(ta)
        history["val_loss"].append(vl); history["val_acc"].append(va)
        marker = ""
        if vl < best_val - 1e-4:
            best_val = vl; best_state = {k: v.detach().cpu().clone()
                                          for k, v in model.state_dict().items()}
            bad = 0; marker = " *"
        else:
            bad += 1
        print(f"  ep {ep:02d}  trL {tl:.4f} trA {ta:.4f}  vaL {vl:.4f} vaA {va:.4f}{marker}")
        if bad >= PATIENCE:
            print(f"  [early stop @ ep {ep}]")
            break
    train_time = time.time() - t0

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE)
            all_pred.append(model(xb).argmax(1).cpu().numpy())
            all_true.append(yb.numpy())
    y_pred = np.concatenate(all_pred); y_true = np.concatenate(all_true)
    test_acc = accuracy_score(y_true, y_pred)
    print(f"  test acc: {test_acc:.4f}   time: {train_time:.1f}s")

    return {
        "name": name,
        "params": n_params,
        "history": history,
        "test_acc": test_acc,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "epochs_run": len(history["train_loss"]),
        "train_time_s": train_time,
    }


results = {}
for name, cls in MODELS.items():
    results[name] = train_one(name, cls)

with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
    json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}, f)


sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, r in results.items():
    h = r["history"]
    axes[0].plot(h["train_acc"], label=f"{name} train", linestyle="--", alpha=0.5)
    axes[0].plot(h["val_acc"], label=f"{name} val")
    axes[1].plot(h["train_loss"], label=f"{name} train", linestyle="--", alpha=0.5)
    axes[1].plot(h["val_loss"], label=f"{name} val")
axes[0].set_title("Accuracy per epoch"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("accuracy")
axes[1].set_title("Loss per epoch"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("cross-entropy")
axes[0].legend(fontsize=7, ncol=2); axes[1].legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "curves.png"), dpi=140)
plt.close()

names = list(results.keys())
accs = [results[n]["test_acc"] for n in names]
plt.figure(figsize=(8, 5))
bars = plt.bar(names, accs, color=sns.color_palette("viridis", len(names)))
for b, a in zip(bars, accs):
    plt.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}",
             ha="center", fontsize=10)
plt.ylim(0, 1.0)
plt.ylabel("test accuracy"); plt.title("UCI HAR — test accuracy by model")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "test_accuracy.png"), dpi=140)
plt.close()

fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(r["y_true"], r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=ACTIVITIES, yticklabels=ACTIVITIES, cbar=False)
    ax.set_title(f"{name}  ({r['test_acc']:.3f})")
    ax.set_xlabel("pred"); ax.set_ylabel("true")
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrices.png"), dpi=140)
plt.close()

summary = pd.DataFrame([{
    "model": n,
    "test_acc": f"{r['test_acc']:.4f}",
    "params": f"{r['params']:,}",
    "epochs_run": r["epochs_run"],
    "train_time_s": f"{r['train_time_s']:.1f}",
} for n, r in results.items()]).sort_values("test_acc", ascending=False)
summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

best = max(results.items(), key=lambda kv: kv[1]["test_acc"])
print("\n========== SUMMARY ==========")
print(summary.to_string(index=False))
print(f"\n>>> BEST MODEL: {best[0]} (test acc = {best[1]['test_acc']:.4f}) <<<")

print(f"\nClassification report for {best[0]}:")
print(classification_report(best[1]["y_true"], best[1]["y_pred"], target_names=ACTIVITIES))

print(f"\n[done] outputs in {OUT_DIR}")
