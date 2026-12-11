"""Small 1D ResNet on the raw 12 leads, trained on random 2.5 s crops; test ECGs scored by averaging
sliding 2.5 s windows (the crop-and-aggregate scheme of Strodthoff et al. 2021). CPU only.

The number of epochs is set from a timing of the first batches so that one run stays well inside
the 45-minute limit on a 4-CPU runner (20 epochs when the machine is fast enough)."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP, BATCH, MAX_EPOCHS, LR, WD = 250, 128, 20, 3e-3, 1e-2
AUG = False
TRAIN_BUDGET = 30 * 60  # seconds for the training loop


def conv(ci, co, k, s=1):
    return nn.Sequential(nn.Conv1d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm1d(co))


class Block(nn.Module):
    def __init__(self, ci, co, k, s):
        super().__init__()
        self.c1, self.c2 = conv(ci, co, k, s), conv(co, co, k)
        nn.init.zeros_(self.c2[1].weight)
        self.sc = nn.Identity() if ci == co and s == 1 else nn.Sequential(
            nn.AvgPool1d(s, ceil_mode=True) if s > 1 else nn.Identity(), conv(ci, co, 1))

    def forward(self, x):
        return F.relu(self.c2(F.relu(self.c1(x))) + self.sc(x))


class Net(nn.Module):
    def __init__(self, n_in=12, n_out=5, w=(32, 64, 96, 128), k=7):
        super().__init__()
        self.stem = nn.Sequential(conv(n_in, 32, k, 2), nn.ReLU(), conv(32, 32, k), nn.ReLU(), conv(32, w[0], k), nn.ReLU())
        blocks, ci = [], w[0]
        for i, co in enumerate(w):
            blocks.append(Block(ci, co, k, 2 if i > 0 else 1))
            ci = co
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * ci, n_out))

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.head(torch.cat([x.mean(-1), x.amax(-1)], 1))


def predict(X_train, y_train, X_test, leads):
    torch.set_num_threads(4)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    Xtr = np.nan_to_num(X_train).transpose(0, 2, 1)
    Xte = np.nan_to_num(X_test).transpose(0, 2, 1)
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32))
    Xte = torch.from_numpy(((Xte - mu) / sd).astype(np.float32))
    y = torch.from_numpy(y_train.astype(np.float32))
    n, T = len(Xtr), Xtr.shape[-1]
    per_epoch = n // BATCH
    model = Net(n_out=y.shape[1])

    def batch(idx):
        s = rng.integers(0, T - CROP + 1, len(idx))
        xb = torch.stack([Xtr[j, :, k:k + CROP] for j, k in zip(idx, s)])
        if AUG:
            xb = xb * (1 + 0.1 * torch.randn(len(idx), xb.shape[1], 1)) + 0.03 * torch.randn_like(xb)
        return xb, y[idx]

    # Time a few steps on a throwaway copy, then fix the epoch count to fit the budget.
    probe = Net(n_out=y.shape[1])
    popt = torch.optim.AdamW(probe.parameters(), lr=LR)
    for i in range(12):
        if i == 2:
            t0 = time.time()
        xb, yb = batch(rng.integers(0, n, BATCH))
        loss = F.binary_cross_entropy_with_logits(probe(xb), yb)
        popt.zero_grad(); loss.backward(); popt.step()
    epoch_s = (time.time() - t0) / 10 * per_epoch
    epochs = int(max(4, min(MAX_EPOCHS, TRAIN_BUDGET // (epoch_s * 1.1))))
    print(f"~{epoch_s:.0f} s per epoch, training {epochs} epochs", flush=True)
    del probe, popt

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=epochs * per_epoch, pct_start=0.2)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(per_epoch):
            xb, yb = batch(perm[i * BATCH:(i + 1) * BATCH])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    model.eval()
    starts = range(0, T - CROP + 1, CROP // 2)
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 256):
            xb = Xte[i:i + 256]
            out.append(torch.stack([torch.sigmoid(model(xb[..., s:s + CROP])) for s in starts]).mean(0))
    return torch.cat(out).numpy().astype(np.float64)
