import os, json, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, precision_recall_fscore_support)

DATA_ROOT = "/Users/tanishahuja/Downloads/human+activity+recognition+using+smartphones/UCI HAR Dataset"
OUT_DIR = "/Users/tanishahuja/Downloads/human+activity+recognition+using+smartphones/results"
SEED = 42; BATCH = 64; MAX_EPOCHS = 50; PATIENCE = 8; LR = 1e-3; VAL_FRAC = 0.1; DROPOUT = 0.4
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else ("mps" if torch.backends.mps.is_available() else "cpu"))
print("device:", DEVICE)

CHANNELS = ["body_acc_x","body_acc_y","body_acc_z",
            "body_gyro_x","body_gyro_y","body_gyro_z",
            "total_acc_x","total_acc_y","total_acc_z"]
ACTIVITIES = ["WALKING","WALK_UP","WALK_DOWN","SITTING","STANDING","LAYING"]


def load_signals(split):
    arrs = []
    for ch in CHANNELS:
        path = os.path.join(DATA_ROOT, split, "Inertial Signals", f"{ch}_{split}.txt")
        arrs.append(pd.read_csv(path, sep=r"\s+", header=None).values)
    X = np.stack(arrs, axis=-1).astype(np.float32)
    y = pd.read_csv(os.path.join(DATA_ROOT, split, f"y_{split}.txt"),
                    sep=r"\s+", header=None).values.ravel() - 1
    return X, y.astype(np.int64)


X_train_full, y_train_full = load_signals("train")
X_test, y_test = load_signals("test")
mean = X_train_full.mean(axis=(0,1), keepdims=True)
std = X_train_full.std(axis=(0,1), keepdims=True) + 1e-8
X_train_full = (X_train_full - mean) / std
X_test = (X_test - mean) / std

full_ds = TensorDataset(torch.from_numpy(X_train_full), torch.from_numpy(y_train_full))
n_val = int(len(full_ds) * VAL_FRAC); n_train = len(full_ds) - n_val
train_ds, val_ds = random_split(full_ds, [n_train, n_val],
                                generator=torch.Generator().manual_seed(SEED))
test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH)
test_loader  = DataLoader(test_ds,  batch_size=BATCH)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerHAR(nn.Module):
    def __init__(self, patch=8, d_model=64, nhead=4, layers=2, dropout=DROPOUT):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(9 * patch, d_model)
        self.pe   = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=128, dropout=dropout,
                                               batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 6)

    def forward(self, x):
        B, T, C = x.shape
        x = x.reshape(B, T // self.patch, self.patch * C)
        x = self.proj(x)
        x = self.pe(x)
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.fc(self.drop(x))


def epoch_pass(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    tot, cor, ls = 0, 0, 0.0
    for xb, yb in loader:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        with torch.set_grad_enabled(train):
            logits = model(xb); loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        ls += loss.item() * xb.size(0)
        cor += (logits.argmax(1) == yb).sum().item()
        tot += xb.size(0)
    return ls/tot, cor/tot


def train_model(name, model_cls):
    print(f"\n========== {name} ==========")
    model = model_cls().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params:,}")
    crit = nn.CrossEntropyLoss()
    opt  = torch.optim.Adam(model.parameters(), lr=LR)
    h = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}
    best_v = float("inf"); best_st = None; bad = 0
    t0 = time.time()
    for ep in range(1, MAX_EPOCHS+1):
        tl, ta = epoch_pass(model, train_loader, crit, opt)
        vl, va = epoch_pass(model, val_loader,   crit)
        h["train_loss"].append(tl); h["train_acc"].append(ta)
        h["val_loss"].append(vl);   h["val_acc"].append(va)
        mark = ""
        if vl < best_v - 1e-4:
            best_v = vl; best_st = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            bad = 0; mark = " *"
        else:
            bad += 1
        print(f"  ep {ep:02d}  trL {tl:.4f} trA {ta:.4f}  vaL {vl:.4f} vaA {va:.4f}{mark}")
        if bad >= PATIENCE:
            print(f"  [early stop @ ep {ep}]"); break
    if best_st is not None: model.load_state_dict(best_st)
    train_time = time.time() - t0

    model.eval()
    pred, true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            pred.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
            true.append(yb.numpy())
    yp = np.concatenate(pred); yt = np.concatenate(true)
    acc = accuracy_score(yt, yp)
    print(f"  test acc: {acc:.4f}  time: {train_time:.1f}s")
    return {"name":name, "params":n_params, "history":h, "test_acc":acc,
            "y_true":yt.tolist(), "y_pred":yp.tolist(),
            "epochs_run":len(h["train_loss"]), "train_time_s":train_time}


new_results = {"Transformer": train_model("Transformer", TransformerHAR)}

prev_path = os.path.join(OUT_DIR, "results.json")
with open(prev_path) as f:
    prev = json.load(f)

ORDER = ["SimpleRNN", "LSTM", "GRU", "1D-CNN", "CNN-LSTM", "Transformer"]
results = {}
for k in ORDER:
    if k in new_results: results[k] = new_results[k]
    elif k in prev:      results[k] = prev[k]

with open(prev_path, "w") as f:
    json.dump(results, f)


sns.set_theme(style="whitegrid")
palette = sns.color_palette("viridis", len(results))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for (name, r), c in zip(results.items(), palette):
    h = r["history"]
    axes[0].plot(h["train_acc"], linestyle="--", alpha=0.45, color=c)
    axes[0].plot(h["val_acc"], label=name, color=c, linewidth=2)
    axes[1].plot(h["train_loss"], linestyle="--", alpha=0.45, color=c)
    axes[1].plot(h["val_loss"], label=name, color=c, linewidth=2)
axes[0].set_title("Validation accuracy per epoch (dashed = train)")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("accuracy"); axes[0].legend()
axes[1].set_title("Validation loss per epoch (dashed = train)")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("cross-entropy"); axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "curves.png"), dpi=140); plt.close()

names = list(results.keys()); accs = [results[n]["test_acc"] for n in names]
plt.figure(figsize=(9,5))
bars = plt.bar(names, accs, color=palette)
for b, a in zip(bars, accs):
    plt.text(b.get_x()+b.get_width()/2, a+0.005, f"{a:.3f}", ha="center", fontsize=10)
plt.ylim(0, 1.0); plt.ylabel("test accuracy")
plt.title("UCI HAR — test accuracy by model")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "test_accuracy.png"), dpi=140); plt.close()

ncols = len(results)
fig, axes = plt.subplots(1, ncols, figsize=(3.7*ncols, 4))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(r["y_true"], r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=ACTIVITIES, yticklabels=ACTIVITIES, cbar=False)
    ax.set_title(f"{name}  ({r['test_acc']:.3f})")
    ax.set_xlabel("pred"); ax.set_ylabel("true")
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrices.png"), dpi=140); plt.close()

f1_rows = []
for name, r in results.items():
    p, rc, f1, _ = precision_recall_fscore_support(r["y_true"], r["y_pred"], zero_division=0)
    for cls_idx, cls in enumerate(ACTIVITIES):
        f1_rows.append({"model": name, "class": cls, "f1": f1[cls_idx]})
f1_df = pd.DataFrame(f1_rows)
piv = f1_df.pivot(index="class", columns="model", values="f1").reindex(ACTIVITIES)[names]

plt.figure(figsize=(10, 5))
piv.plot(kind="bar", ax=plt.gca(), color=palette, width=0.85)
plt.ylim(0, 1.05); plt.ylabel("F1 score"); plt.xlabel("activity")
plt.title("Per-class F1 score by model")
plt.xticks(rotation=20)
plt.legend(loc="lower right", fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "per_class_f1.png"), dpi=140); plt.close()

pr_rows = []
for name, r in results.items():
    p, rc, f1, _ = precision_recall_fscore_support(r["y_true"], r["y_pred"],
                                                   average="weighted", zero_division=0)
    pr_rows.append({"model": name, "precision": p, "recall": rc, "f1": f1,
                    "accuracy": r["test_acc"]})
pr_df = pd.DataFrame(pr_rows)
pr_df.to_csv(os.path.join(OUT_DIR, "metrics_weighted.csv"), index=False)

plt.figure(figsize=(10, 5))
x = np.arange(len(pr_df)); w = 0.2
plt.bar(x-1.5*w, pr_df["accuracy"],  w, label="accuracy")
plt.bar(x-0.5*w, pr_df["precision"], w, label="precision")
plt.bar(x+0.5*w, pr_df["recall"],    w, label="recall")
plt.bar(x+1.5*w, pr_df["f1"],        w, label="F1")
plt.xticks(x, pr_df["model"], rotation=15)
plt.ylim(0, 1.05); plt.ylabel("score")
plt.title("Weighted classification metrics by model")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "metrics_weighted.png"), dpi=140); plt.close()

summary = pd.DataFrame([{
    "model": n, "test_acc": f"{r['test_acc']:.4f}",
    "params": r["params"], "epochs_run": r["epochs_run"],
    "train_time_s": f"{r['train_time_s']:.1f}",
} for n, r in results.items()]).sort_values("test_acc", ascending=False)
summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

best = max(results.items(), key=lambda kv: kv[1]["test_acc"])
print("\n========== SUMMARY ==========")
print(summary.to_string(index=False))
print(f"\n>>> BEST: {best[0]} ({best[1]['test_acc']:.4f}) <<<")
print("\nclassification report (best):")
print(classification_report(best[1]["y_true"], best[1]["y_pred"], target_names=ACTIVITIES))
print("\n[done]")
