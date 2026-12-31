"""Compact, supervised waveform classifier for the Cureboard PTB-XL benchmark.
One row is an anonymized research recording. No patient-level output is published.
"""

import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv(a, b, k=5, s=1, act=True):
    layers = [
        nn.Conv2d(a, b, (1, k), stride=(1, s), padding=(0, k // 2), bias=False),
        nn.BatchNorm2d(b),
    ]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(width, max(8, width // 6)),
            nn.SiLU(),
            nn.Linear(max(8, width // 6), width),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * (2.0 * self.gate(x.mean((-2, -1)))[:, :, None, None])


class Residual(nn.Module):
    def __init__(self, a, b, k, s, gate=False):
        super().__init__()
        self.skip = (
            nn.Identity()
            if a == b and s == 1
            else nn.Sequential(nn.AvgPool2d((1, s)), conv(a, b, 1, act=False))
        )
        self.body = nn.Sequential(
            conv(a, b, k, s),
            conv(b, b, k, act=False),
            Gate(b) if gate else nn.Identity(),
        )

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x), inplace=True)


class WaveNet(nn.Module):
    def __init__(self, k=7, width=24, pre=0, extra=0, pool=0, gate=False, delta=False):
        super().__init__()
        w = width
        self.pre = pre
        self.pool = pool
        self.delta = delta
        self.blocks = nn.Sequential(
            conv(24 if delta else 12, w, k + 4, 2),
            Residual(w, w, k, 1, gate),
            Residual(w, 2 * w, k, 2, gate),
            *([Residual(2 * w, 2 * w, k, 1)] if extra else []),
            Residual(2 * w, 3 * w, k, 2, gate),
            Residual(3 * w, 5 * w, 5, 2, gate),
        )
        self.out = nn.Sequential(
            nn.BatchNorm1d(10 * w), nn.Dropout(0.22), nn.Linear(10 * w, 5)
        )

    def forward(self, x):
        x = x - x.mean(1, keepdim=True)
        if self.pre:
            q = F.avg_pool1d(
                x.transpose(1, 2),
                self.pre,
                stride=1,
                padding=self.pre // 2,
                count_include_pad=False,
            )
            x = x - q.transpose(1, 2)
        if self.delta:
            d = torch.diff(x, dim=1, prepend=x[:, 0:1])
            x = torch.cat([x, 1.8 * d], 2)
        x = self.blocks(
            x.permute(0, 2, 1)
            .unsqueeze(2)
            .contiguous(memory_format=torch.channels_last)
        )
        avg = x.mean((-1, -2))
        m = (
            x.amax((-1, -2))
            if not self.pool
            else (x.square().mean((-1, -2)) + 1.0e-6).sqrt()
        )
        return self.out(torch.cat((avg, m), 1))


def get_batch(array, i, start, span):
    grid = start.reshape(-1, 1) + np.arange(span)[None, :]
    return torch.from_numpy(np.asarray(array[i[:, None], grid, :], dtype=np.float32))


def predictions(net, xc, rows, span, batch, passes=7):
    net.eval()
    res = []
    with torch.inference_mode():
        for ix in range(0, len(rows), batch):
            ids = rows[ix : ix + batch]
            preds = []
            for off in np.linspace(0, 1000 - span, passes, dtype=int):
                x = get_batch(xc, ids, np.full(len(ids), off), span)
                preds.append(net(x))
            res.append(torch.stack(preds, 0).mean(0).numpy())
    return np.concatenate(res)


def fit(
    x,
    y,
    tr,
    va,
    Xval,
    *,
    seed=872,
    span=288,
    epochs=20,
    width=24,
    k=7,
    mix=0.0,
    batch=144,
    maxlr=0.006,
    noise=0.0,
    pre=0,
    pool=0,
    extra=0,
    gate=False,
    delta=False,
    log=None,
    until=None,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = WaveNet(k, width, pre, extra, pool, gate, delta).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=maxlr, weight_decay=0.025)
    steps = len(tr) // batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=maxlr,
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.16,
        div_factor=10,
        final_div_factor=65,
    )
    ty = torch.from_numpy(np.array(y, dtype=np.float32))
    t = time.monotonic()
    for epoch in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(tr)
        acc = 0.0
        for j in range(steps):
            ii = perm[j * batch : (j + 1) * batch]
            xx = get_batch(x, ii, rng.integers(0, 1001 - span, len(ii)), span)
            target = ty[ii]
            xx = xx * torch.exp(torch.randn((len(ii), 1, 1)) * 0.095)
            if noise > 0.0:
                xx = (
                    xx * (1 + torch.randn((len(ii), 1, 12)) * 0.026)
                    + torch.randn_like(xx) * noise
                )
            if mix > 0.0 and rng.random() < 0.56:
                l = float(rng.beta(mix, mix))
                l = max(l, 1.0 - l)
                r = torch.randperm(len(ii))
                xx = xx * l + xx[r] * (1.0 - l)
                target = target * l + target[r] * (1.0 - l)
            opt.zero_grad(set_to_none=True)
            logits = net(xx)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            opt.step()
            scheduler.step()
            acc += loss.item()
            if log and epoch == 1 and j == min(15, steps - 1):
                log(
                    "forecast per epoch",
                    round((time.monotonic() - t) * steps / (j + 1), 1),
                    "s",
                )
        if log:
            log(
                "epoch",
                epoch,
                "loss",
                round(acc / steps, 5),
                "elapsed",
                round(time.monotonic() - t, 1),
            )
            if epoch in {5, 10, 15} and epoch != epochs:
                log("validation", predictions(net, Xval, va, span, batch, 4))
        if until and time.monotonic() > until:
            # Prefer a complete earlier member if time runs out mid-fit.
            if epoch < epochs and log is None:
                return None
            break
    return predictions(net, Xval, va, span, batch)


# Changes in each lead are an additional input for some, but not all,
# ensemble members. The raw centered signal is retained in every model.
SETTINGS = [
    dict(
        seed=559, span=256, width=32, epochs=22, k=5, extra=1, delta=True, maxlr=0.004
    ),
    dict(seed=0, span=256, width=32, epochs=21, k=5, extra=1, maxlr=0.004),
    dict(
        seed=472, span=240, width=32, epochs=23, k=5, gate=True, delta=True, maxlr=0.004
    ),
    dict(
        seed=196, span=240, width=32, epochs=26, k=7, extra=1, maxlr=0.0045, noise=0.005
    ),
    dict(
        seed=109,
        span=256,
        width=32,
        epochs=25,
        k=5,
        extra=1,
        gate=True,
        delta=True,
        maxlr=0.004,
    ),
]


def predict(X_train, y_train, X_test, leads):
    """Return five continuous ranking scores per record. No thresholding."""
    t0 = time.monotonic()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if X_train.shape[1:] != (1000, 12) or y_train.shape != (len(X_train), 5):
        raise ValueError("Expected the Cureboard PTB-XL arrays")
    if X_test.shape[1:] != (1000, 12):
        raise ValueError("Unexpected input shape")
    train = np.arange(len(X_train))
    test = np.arange(len(X_test))
    outputs = []
    costs = []
    deadline = t0 + 36 * 60
    for cfg in SETTINGS:
        start = time.monotonic()
        if costs and start + 1.12 * np.median(costs) > deadline:
            break
        q = fit(
            X_train,
            y_train,
            train,
            test,
            X_test,
            batch=96,
            until=deadline if outputs else None,
            **cfg,
        )
        if q is None:
            break
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite score")
        outputs.append(q)
        costs.append(time.monotonic() - start)
        print(
            "Fitted member",
            len(outputs),
            "in",
            round(costs[-1], 1),
            "seconds",
            flush=True,
        )
    return np.mean(outputs, axis=0, dtype=np.float64)
