"""
SWR Classifier — small 1D CNN with data augmentation
=====================================================
Changes from v1:
  - Smaller architecture (fewer filters, 2 conv blocks not 3)
  - Data augmentation during training:
      * amplitude jitter (random scale 0.7-1.3)
      * additive gaussian noise
      * random time shift (±10 samples)
  - Early stopping — halts when val loss stops improving
  - Cosine LR warmup then decay

Requirements:
    pip install torch scikit-learn numpy matplotlib
"""

import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================================================
# CONFIGURATION
# ============================================================

SAVE_PATH  = '/media/ben3X/(C)LFP_Ripples/Processed/01_29_24'
MODEL_PATH = f'{SAVE_PATH}/swr_cnn.pt'

SNIPPET_SEC    = 0.150
N_TRACKS       = 2
BATCH_SIZE     = 32
N_EPOCHS       = 150
LR             = 5e-4
EARLY_STOP     = 20    # stop if val loss doesn't improve for this many epochs
SEED           = 42

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")

lfp             = np.load(f'{SAVE_PATH}/lfp.npy')
ripple_filtered = np.load(f'{SAVE_PATH}/ripple_filtered.npy')
fs              = int(np.load(f'{SAVE_PATH}/fs.npy')[0])

with open(f'{SAVE_PATH}/validated_ripples.json') as f:
    candidates = json.load(f)

with open(f'{SAVE_PATH}/labels.json') as f:
    labels_raw = json.load(f)

hipp_ch     = 0
half        = int(SNIPPET_SEC / 2 * fs)
snippet_len = 2 * half

print(f"fs={fs}  snippet={snippet_len} samples ({SNIPPET_SEC*1000:.0f} ms)")

# ============================================================
# BUILD DATASET
# ============================================================

print("Extracting snippets...")

X    = []
y    = []
idxs = []

def znorm(x):
    std = x.std()
    if std < 1e-10:
        return x - x.mean()
    return (x - x.mean()) / std

for idx_str, entry in labels_raw.items():

    lbl = entry['label']

    if lbl == -1:
        continue

    idx    = int(idx_str)
    cand   = candidates[idx]
    center = (cand['start_sample'] + cand['end_sample']) // 2
    start  = center - half
    stop   = center + half

    if start < 0 or stop > lfp.shape[0]:
        continue

    raw_snip    = lfp[start:stop, hipp_ch].astype(np.float32)
    ripple_snip = ripple_filtered[start:stop, hipp_ch].astype(np.float32)

    snippet = np.stack([znorm(raw_snip), znorm(ripple_snip)], axis=0)

    X.append(snippet)
    y.append(1 if lbl == 1 else 0)
    idxs.append(idx)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

n_real = y.sum()
n_fp   = (y == 0).sum()

print(f"Dataset: {len(y)} examples  ({n_real} real, {n_fp} false positive)")

# ============================================================
# TRAIN / VAL SPLIT
# ============================================================

X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
    X, y, idxs,
    test_size=0.20,
    stratify=y,
    random_state=SEED
)

print(f"Train: {len(y_train)}   Val: {len(y_val)}")

# ============================================================
# DATASET WITH AUGMENTATION
# ============================================================

class SnippetDataset(Dataset):

    def __init__(self, X, y, augment=False):
        self.X       = torch.from_numpy(X)
        self.y       = torch.from_numpy(y)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):

        x = self.X[i].clone()

        if self.augment:

            # 1. Amplitude jitter — scale each track independently.
            #    Forces model to rely on shape not absolute amplitude.
            for track in range(x.shape[0]):
                scale = 0.7 + 0.6 * torch.rand(1).item()
                x[track] = x[track] * scale

            # 2. Additive gaussian noise — makes model robust to
            #    varying noise floors across recording modalities.
            x = x + 0.05 * torch.randn_like(x)

            # 3. Random time shift ±10 samples — small shift so the
            #    ripple stays centred but exact alignment doesn't matter.
            shift = torch.randint(-10, 11, (1,)).item()
            if shift > 0:
                x = torch.cat([x[:, shift:],
                                torch.zeros(x.shape[0], shift)], dim=1)
            elif shift < 0:
                x = torch.cat([torch.zeros(x.shape[0], -shift),
                                x[:, :shift]], dim=1)

            # 4. Random channel flip — occasionally swap raw/ripple tracks.
            #    Prevents model from over-relying on track order.
            if torch.rand(1).item() < 0.2:
                x = x.flip(0)

        return x, self.y[i]


train_loader = DataLoader(
    SnippetDataset(X_train, y_train, augment=True),
    batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    SnippetDataset(X_val, y_val, augment=False),
    batch_size=BATCH_SIZE, shuffle=False
)

# ============================================================
# MODEL — smaller than v1
# ============================================================
#
# Two conv blocks instead of three, fewer filters (8 → 16 instead
# of 16 → 32 → 64). Total params ~10x fewer than v1.
#
# Block 1 (kernel 7, ~7ms): detects individual ripple cycles
# Block 2 (kernel 15, ~15ms): detects burst envelope shape
#
# ============================================================

class SWR_CNN(nn.Module):

    def __init__(self, n_tracks):

        super().__init__()

        self.conv = nn.Sequential(

            # block 1 — individual cycles
            nn.Conv1d(n_tracks, 8, kernel_size=7, padding=3),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),

            # block 2 — burst envelope
            nn.Conv1d(8, 16, kernel_size=15, padding=7),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Dropout(0.3),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 8, 32),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.classifier(self.conv(x))


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = SWR_CNN(N_TRACKS).to(device)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model parameters: {n_params:,}  (v1 had ~25k, this has ~{n_params//1000}k)")

# ============================================================
# LOSS — weighted for class imbalance
# ============================================================

weight = torch.tensor(
    [n_real / len(y_train), n_fp / len(y_train)],
    dtype=torch.float32
).to(device)

criterion = nn.CrossEntropyLoss(weight=weight)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, N_EPOCHS)

# ============================================================
# TRAINING LOOP WITH EARLY STOPPING
# ============================================================

train_losses, val_losses = [], []
train_accs,   val_accs   = [], []

best_val_loss    = np.inf
epochs_no_improve = 0
best_epoch        = 0

print(f"\nTraining (max {N_EPOCHS} epochs, early stop after "
      f"{EARLY_STOP} epochs no improvement)...\n")

for epoch in range(N_EPOCHS):

    # --- train ---
    model.train()
    t_loss, t_correct, t_total = 0.0, 0, 0

    for xb, yb in train_loader:

        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss   = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        t_loss    += loss.item() * len(yb)
        t_correct += (logits.argmax(1) == yb).sum().item()
        t_total   += len(yb)

    scheduler.step()

    # --- validate ---
    model.eval()
    v_loss, v_correct, v_total = 0.0, 0, 0

    with torch.no_grad():

        for xb, yb in val_loader:

            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss   = criterion(logits, yb)

            v_loss    += loss.item() * len(yb)
            v_correct += (logits.argmax(1) == yb).sum().item()
            v_total   += len(yb)

    t_loss /= t_total
    v_loss /= v_total
    t_acc   = t_correct / t_total
    v_acc   = v_correct / v_total

    train_losses.append(t_loss)
    val_losses.append(v_loss)
    train_accs.append(t_acc)
    val_accs.append(v_acc)

    improved = v_loss < best_val_loss

    if improved:
        best_val_loss     = v_loss
        best_epoch        = epoch + 1
        epochs_no_improve = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        epochs_no_improve += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch+1:3d}/{N_EPOCHS}  "
            f"train loss={t_loss:.4f} acc={t_acc:.3f}  "
            f"val loss={v_loss:.4f} acc={v_acc:.3f}"
            + (' ← best' if improved else
               f'  (no improve {epochs_no_improve}/{EARLY_STOP})')
        )

    if epochs_no_improve >= EARLY_STOP:
        print(f"\nEarly stopping at epoch {epoch+1} "
              f"(best was epoch {best_epoch})")
        break

print(f"\nBest val loss: {best_val_loss:.4f} at epoch {best_epoch}")
print(f"Model saved to {MODEL_PATH}")

# ============================================================
# EVALUATION
# ============================================================

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

all_preds  = []
all_probs  = []
all_labels = []

with torch.no_grad():

    for xb, yb in val_loader:

        xb     = xb.to(device)
        logits = model(xb)
        probs  = torch.softmax(logits, dim=1)[:, 1]

        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(yb.numpy())

all_preds  = np.array(all_preds)
all_probs  = np.array(all_probs)
all_labels = np.array(all_labels)

print("\n" + "="*50)
print("VALIDATION SET RESULTS")
print("="*50)
print(classification_report(
    all_labels, all_preds,
    target_names=['false positive', 'real ripple']
))

# ============================================================
# PLOTS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

epochs_ran = len(train_losses)

axes[0].plot(train_losses, label='train', color='steelblue')
axes[0].plot(val_losses,   label='val',   color='orange')
axes[0].axvline(best_epoch - 1, color='green', linestyle='--',
                label=f'best (ep {best_epoch})')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Loss curves\n(gap = overfitting; should be narrow)')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(train_accs, label='train', color='steelblue')
axes[1].plot(val_accs,   label='val',   color='orange')
axes[1].axvline(best_epoch - 1, color='green', linestyle='--')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Accuracy')
axes[1].legend()
axes[1].grid(alpha=0.3)

cm   = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(cm, display_labels=['false pos', 'real'])
disp.plot(ax=axes[2], colorbar=False)
axes[2].set_title('Confusion matrix (val set)')

plt.tight_layout()
plt.savefig(f'{SAVE_PATH}/cnn_training_results.png', dpi=150)
plt.show()

print(f"Plot saved to {SAVE_PATH}/cnn_training_results.png")

# ============================================================
# SCORE ALL CANDIDATES
# ============================================================

print("\nScoring all candidates...")

model.eval()
scored = []

for idx, cand in enumerate(candidates):

    center = (cand['start_sample'] + cand['end_sample']) // 2
    start  = center - half
    stop   = center + half

    if start < 0 or stop > lfp.shape[0]:
        scored.append({**cand, 'cnn_prob': 0.0, 'cnn_label': 0})
        continue

    raw_snip    = lfp[start:stop, hipp_ch].astype(np.float32)
    ripple_snip = ripple_filtered[start:stop, hipp_ch].astype(np.float32)

    snippet = np.stack([znorm(raw_snip), znorm(ripple_snip)], axis=0)
    tensor  = torch.from_numpy(snippet).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = torch.softmax(model(tensor), dim=1)[0, 1].item()

    scored.append({
        **cand,
        'cnn_prob':  round(prob, 4),
        'cnn_label': int(prob >= 0.5),
    })

with open(f'{SAVE_PATH}/candidates_scored.json', 'w') as f:
    json.dump(scored, f, indent=2)

accepted = [s for s in scored if s['cnn_label'] == 1]

with open(f'{SAVE_PATH}/validated_ripples_cnn.json', 'w') as f:
    json.dump(accepted, f, indent=2)

n_accepted = len(accepted)
hours      = (lfp.shape[0] / fs) / 3600

print(f"\nScored {len(scored)} candidates")
print(f"Accepted: {n_accepted}  "
      f"({n_accepted / hours:.0f} ripples/hour, "
      f"{n_accepted / hours / 60:.1f} ripples/min)")
print(f"Saved scored list → candidates_scored.json")
print(f"Saved accepted list → validated_ripples_cnn.json")
print("\nDone!")