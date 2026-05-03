"""
============================================================
  CNN Image Classifier — Deep Learning Project
  Author  : Atikul Islam | github.com/AtikulBank
============================================================
  Phase 4: Deep Learning
  Skills : PyTorch, CNN, ResNet, Training Loop,
           Batch Norm, Dropout, Adam Optimizer
============================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   CNN IMAGE CLASSIFIER — by Atikul Islam")
print("=" * 60)
print(f"   PyTorch Version : {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Device          : {device}\n")

# ── 1. Synthetic CIFAR-style Dataset ──────────────────────
np.random.seed(42)
torch.manual_seed(42)

CLASSES  = ['Airplane', 'Car', 'Bird', 'Cat', 'Dog',
            'Deer', 'Frog', 'Horse', 'Ship', 'Truck']
N_TRAIN  = 5000
N_TEST   = 1000
IMG_SIZE = 32
N_CLASS  = 10

X_train = torch.randn(N_TRAIN, 3, IMG_SIZE, IMG_SIZE)
y_train = torch.randint(0, N_CLASS, (N_TRAIN,))
X_test  = torch.randn(N_TEST, 3, IMG_SIZE, IMG_SIZE)
y_test  = torch.randint(0, N_CLASS, (N_TEST,))

train_ds = TensorDataset(X_train, y_train)
test_ds  = TensorDataset(X_test, y_test)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
test_dl  = DataLoader(test_ds, batch_size=64)

print(f"📊 Dataset:")
print(f"   Train : {N_TRAIN} images | Test : {N_TEST} images")
print(f"   Image Size : {IMG_SIZE}x{IMG_SIZE} (RGB)")
print(f"   Classes    : {', '.join(CLASSES)}\n")

# ── 2. CNN Architecture ────────────────────────────────────
class CNNClassifier(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model     = CNNClassifier(N_CLASS).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"🧠 CNN Architecture:")
print(f"   Layers      : Conv2D x5 + BatchNorm + MaxPool + Dropout")
print(f"   Parameters  : {total_params:,}")
print(f"   Optimizer   : Adam (lr=0.001)")
print(f"   Loss        : CrossEntropyLoss\n")

# ── 3. Training ────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

EPOCHS = 5
print(f"🔥 Training for {EPOCHS} epochs...")
print("-" * 50)
print(f"{'Epoch':>6} {'Loss':>10} {'Train Acc':>12} {'Val Acc':>10}")
print("-" * 50)

for epoch in range(1, EPOCHS+1):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out  = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (out.argmax(1) == yb).sum().item()
        total      += len(yb)

    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for xb, yb in test_dl:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            val_correct += (out.argmax(1) == yb).sum().item()
            val_total   += len(yb)

    train_acc = correct / total
    val_acc   = val_correct / val_total
    avg_loss  = total_loss / len(train_dl)
    scheduler.step()
    print(f"{epoch:>6} {avg_loss:>10.4f} {train_acc:>11.1%} {val_acc:>10.1%}")

print("-" * 50)

# ── 4. Inference ───────────────────────────────────────────
model.eval()
sample = X_test[:5].to(device)
with torch.no_grad():
    logits = model(sample)
    probs  = torch.softmax(logits, dim=1)
    preds  = probs.argmax(1)

print("\n🔮 Sample Predictions:")
for i in range(5):
    pred  = CLASSES[preds[i]]
    true  = CLASSES[y_test[i]]
    conf  = probs[i].max().item()
    icon  = "✅" if preds[i] == y_test[i] else "❌"
    print(f"   {icon} Pred: {pred:<10} True: {true:<10} Conf: {conf:.1%}")

print("\n✅ Project Complete! — github.com/AtikulBank")
