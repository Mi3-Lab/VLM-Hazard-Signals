"""Causal temporal classifiers over the current and preceding observations."""
import copy

import numpy as np
import torch

from .metrics import average_precision
from .mlp import BATCH, DEVICE, FOLDS, GRID, MAX_EPOCHS, PATIENCE, Scaler, choose

WIDTH, STEPS = 128, 11  # one second at 10 Hz, including the current observation
TIME_CONSTANTS = (0.1, 0.25, 0.5, 1.0)


class GRU(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.project = torch.nn.Linear(dim, WIDTH)
        self.gru = torch.nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.drop = torch.nn.Dropout(0.2)
        self.out = torch.nn.Linear(WIDTH, 1)

    def forward(self, x, length):
        h = self.gru(self.project(x))[0]
        return self.out(self.drop(h[torch.arange(len(x), device=x.device), length - 1]))[:, 0]


class TCN(torch.nn.Module):
    """Three residual causal convolutions, kernel size 3."""

    def __init__(self, dim, dilations=(1, 2, 4)):
        super().__init__()
        self.dilations = dilations
        self.project = torch.nn.Linear(dim, WIDTH)
        self.conv = torch.nn.ModuleList(torch.nn.Conv1d(WIDTH, WIDTH, 3, dilation=d) for d in dilations)
        self.drop = torch.nn.Dropout(0.2)
        self.out = torch.nn.Linear(WIDTH, 1)

    def forward(self, x, length):
        h = self.project(x).transpose(1, 2)
        for conv, d in zip(self.conv, self.dilations):
            h = h + self.drop(torch.relu(conv(torch.nn.functional.pad(h, (2 * d, 0)))))
        return self.out(h[torch.arange(len(x), device=x.device), :, length - 1])[:, 0]


class Windows:
    """Windows of up to STEPS observations that end at a given row and never cross into another video.

    Early windows are shorter; positions after the last observation are zero and are never read.
    """

    def __init__(self, x, first_row):
        rows = np.arange(len(x))
        start = np.maximum(first_row, rows - STEPS + 1)
        self.x = torch.as_tensor(x, device=DEVICE)
        self.start = torch.as_tensor(start, device=DEVICE)
        self.length = torch.as_tensor(rows - start + 1, device=DEVICE)
        self.step = torch.arange(STEPS, device=DEVICE)

    def __call__(self, rows):
        length = self.length[rows]
        valid = self.step < length[:, None]
        index = torch.where(valid, self.start[rows][:, None] + self.step, 0)
        return self.x[index] * valid[..., None], length


def first_rows(starts):
    """Row of the first observation of the video that each row belongs to."""
    return np.maximum.accumulate(np.where(starts, np.arange(len(starts)), 0))


@torch.inference_mode()
def predict(net, windows, rows):
    net.eval()
    rows = torch.as_tensor(rows, device=DEVICE)
    return torch.cat([net(*windows(rows[i:i + 4096])) for i in range(0, len(rows), 4096)]).double().cpu().numpy()


def train(kind, windows, y, rows, seed, lr, weight_decay, epochs, held_out=None):
    """rows, held_out: row numbers of the observations to fit and to stop early on."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    net = {"gru": GRU, "tcn": TCN}[kind](windows.x.shape[1]).to(DEVICE)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    order = torch.Generator().manual_seed(seed)
    rows = torch.as_tensor(rows, device=DEVICE)
    target = torch.as_tensor(np.asarray(y, np.float32), device=DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss = torch.nn.BCEWithLogitsLoss()
    best_ap, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        shuffled = rows[torch.randperm(len(rows), generator=order).to(DEVICE)]
        for i in range(0, len(rows), BATCH):
            b = shuffled[i:i + BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss(net(*windows(b)), target[b]).backward()
            optimizer.step()
        if held_out is not None:
            ap = average_precision(y[held_out], predict(net, windows, held_out))
            if ap > best_ap:
                best_ap, best_epoch, best_state = ap, epoch, copy.deepcopy(net.state_dict())
            if epoch - best_epoch >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best_ap, best_epoch


def cross_validate(kind, x, y, fold, starts):
    results = {k: [] for k in GRID}
    for f in range(FOLDS):
        fit, out = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        windows = Windows(Scaler(x[fit])(x), first_rows(starts))
        for lr, wd in GRID:
            _, ap, epoch = train(kind, windows, y, fit, 0, lr, wd, MAX_EPOCHS, out)
            results[lr, wd].append((ap, epoch))
    return choose(results)


def fit(kind, x, y, starts, seed, setting):
    scaler = Scaler(x)
    windows = Windows(scaler(x), first_rows(starts))
    net, *_ = train(kind, windows, y, np.arange(len(x)), seed, setting["lr"], setting["weight_decay"], setting["epochs"])
    return lambda new, new_starts: predict(net, Windows(scaler(new), first_rows(new_starts)), np.arange(len(new)))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


def moving_average(p, time, starts, tau):
    """Causal exponential moving average with time constant `tau` in seconds, restarted at every video."""
    out = np.asarray(p, float).copy()
    alpha = 1 - np.exp(-np.diff(time, prepend=time[0]) / tau)
    for i in range(1, len(out)):
        if not starts[i]:
            out[i] = alpha[i] * p[i] + (1 - alpha[i]) * out[i - 1]
    return out
