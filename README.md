# Human Activity Recognition using Smartphone Sensor Data

A comparative study of deep learning architectures for classifying daily human activities from smartphone accelerometer and gyroscope signals on the **UCI HAR Dataset**.

Six activities are classified from 2.56-second windows of 9 raw inertial channels (body acceleration, total acceleration, body angular velocity — all tri-axial):

`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`

---

## Models compared

Five deep-learning base architectures plus one advanced (2024-era) Transformer encoder, trained under an identical protocol so the comparison is fair.

| Rank | Model | Test Acc | Params | Epochs | Train time |
|------|----------------|---------|---------|--------|------------|
| 1 | **1D-CNN** | **0.9264** | 106 118 | 29 | 29 s |
| 2 | Transformer (PatchTST/iTransformer-inspired) | 0.9233 | 72 006 | 25 | 38 s |
| 3 | GRU | 0.9009 | 39 750 | 38 | 1022 s |
| 4 | LSTM | 0.8965 | 52 870 | 22 | 39 s |
| 5 | SimpleRNN | 0.7764 | 13 510 | 14 | 155 s |
| 6 | CNN-LSTM | 0.6339 | 57 158 | 11 | 11 s |

**Best model: 1D-CNN — 92.64% test accuracy.**

---

## Results at a glance

### Test accuracy by model

![Test accuracy](results/test_accuracy.png)

The 1D-CNN narrowly beats the Transformer; both clearly out-perform the recurrent baselines. The CNN-LSTM hybrid under-converges under the uniform learning rate.

### Weighted accuracy / precision / recall / F1

![Weighted metrics](results/metrics_weighted.png)

For balanced datasets like this one, accuracy and F1 track each other closely, so the same ranking holds across all four metrics.

### Per-epoch training curves

![Loss and accuracy curves](results/curves.png)

Solid lines are validation, dashed lines are training. For the better models, the train and validation curves stay close — confirming that dropout (p = 0.4) and early stopping (patience = 8) successfully controlled overfitting on this ~7 k-window dataset.

### Confusion matrices

![Confusion matrices](results/confusion_matrices.png)

Almost all errors of the top models are concentrated in the SITTING ↔ STANDING pair. Both are static postures with a similar gravity vector at the waist, so the residual confusion is intrinsic to waist-mounted sensor placement, not a model failure.

### Per-class F1 by model

![Per-class F1](results/per_class_f1.png)

The dynamic activities (walking variants, laying) are classified almost perfectly by every reasonable model. The gap between models is driven by their handling of the static SITTING and STANDING classes.

---

## Methodology

- **Input:** raw 9-channel × 128-timestep windows (no hand-crafted features)
- **Preprocessing:** per-channel z-score standardisation, statistics fitted on training data only (no test-set leakage)
- **Train / val / test split:** 6 617 / 735 / 2 947 (subject-disjoint test set)
- **Loss:** Categorical Cross-Entropy
- **Optimiser:** Adam, lr = 1 × 10⁻³
- **Regularisation:** Dropout p = 0.4 + Early Stopping (patience = 8 on validation loss)
- **Batch size:** 64, max 50 epochs
- **Best-checkpoint restoration** before final test evaluation
- **Reproducibility:** fixed random seed (42)

---

## Architectures

| Model | Description |
|-------|-------------|
| **SimpleRNN** | 2 stacked vanilla RNN layers (tanh, hidden 64). Baseline; suffers from vanishing gradients across 128 timesteps. |
| **LSTM** | 2 stacked LSTM layers (hidden 64). Gating fixes the vanishing-gradient problem. |
| **GRU** | 2 stacked GRU layers (hidden 64). Lighter alternative to LSTM. |
| **1D-CNN** | 4 conv layers (64, 64, 128, 128 filters) → adaptive max-pool → dense head. Local convolutions match the physics of HAR windows. |
| **CNN-LSTM** | 2 conv layers (DeepConvLSTM-style feature extractor) → LSTM(64) → dense. |
| **Transformer** | Patch-based encoder (16 patches × 8 timesteps), d_model 64, 4 heads, 2 layers, sinusoidal positional encoding, GELU. Inspired by PatchTST (ICLR 2023) and iTransformer (ICLR 2024). |

---

## Repository layout

```
.
├── har_train_compare.py            # Train SimpleRNN, LSTM, GRU, 1D-CNN, CNN-LSTM
├── train_transformer_and_finalize.py  # Train Transformer; regenerate all plots
├── results/
│   ├── curves.png                  # Per-epoch train/val accuracy & loss
│   ├── test_accuracy.png           # Test-accuracy bar chart
│   ├── confusion_matrices.png      # Confusion matrix per model
│   ├── per_class_f1.png            # Per-class F1 score per model
│   ├── metrics_weighted.png        # Weighted accuracy/precision/recall/F1
│   ├── metrics_weighted.csv
│   ├── summary.csv
│   └── results.json                # Full training histories + predictions
├── LICENSE
└── README.md
```

> The UCI HAR dataset itself is **not** committed — download it from the
> [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
> and place the unzipped `UCI HAR Dataset/` folder in the project root.

---

## How to run

### 1. Install dependencies

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn
```

### 2. Get the dataset

Download the zip from the UCI Machine Learning Repository and unzip into the project root so the path is:

```
./UCI HAR Dataset/train/...
./UCI HAR Dataset/test/...
```

### 3. Train the base models

```bash
python har_train_compare.py
```

This trains SimpleRNN, LSTM, GRU, 1D-CNN and CNN-LSTM, then writes plots and a summary into `results/`.

### 4. Train the Transformer and regenerate the merged plots

```bash
python train_transformer_and_finalize.py
```

Adds the Transformer to `results.json` and re-renders every plot to include all six models.

---

## Key findings

- **1D-CNN won** because the discriminative information in a 2.56 s window is local in time (footstep shape, gravity orientation, gyroscope spikes); convolutions are the right inductive bias for this scale of problem.
- **Transformer was a close second** at 0.9233 with *fewer* parameters than the CNN. Modern attention-based architectures don't automatically beat CNNs on small datasets with short windows.
- **LSTM ≈ GRU at ~90%.** Both gating mechanisms solve the vanishing-gradient problem that limits SimpleRNN.
- **SimpleRNN underperforms** because of vanishing gradients across the 128-timestep window.
- **CNN-LSTM under-converged** at the uniform 1e-3 learning rate. Hybrid CNN-RNN models are sensitive to learning-rate scheduling.
- **Residual errors are concentrated in the SITTING ↔ STANDING pair.** Both are static postures with a similar gravity vector at the waist — this confusion is intrinsic to waist-mounted sensor placement, not a model failure.

---

## Per-class performance of the best model (1D-CNN)

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|------|---------|
| WALKING            | 1.00 | 0.95 | 0.97 | 496 |
| WALKING_UPSTAIRS   | 0.98 | 0.94 | 0.96 | 471 |
| WALKING_DOWNSTAIRS | 0.89 | 1.00 | 0.94 | 420 |
| SITTING            | 0.86 | 0.80 | 0.83 | 491 |
| STANDING           | 0.84 | 0.88 | 0.86 | 532 |
| LAYING             | 0.99 | 1.00 | 1.00 | 537 |
| **Accuracy**       |      |      | **0.93** | **2 947** |

---

## Reference

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* 21st European Symposium on Artificial Neural Networks (ESANN), Bruges, Belgium.

## Author

**Tanish Ahuja**
