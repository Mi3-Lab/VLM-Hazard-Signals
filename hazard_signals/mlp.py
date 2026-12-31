"""Frame-level classifier on frozen features: training, model selection, and prediction."""
import copy
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from .metrics import average_precision

GRID = [(lr, wd) for lr in (1e-3, 3e-4) for wd in (1e-4, 1e-2)]
BATCH, MAX_EPOCHS, PATIENCE, FOLDS, SEEDS = 256, 50, 7, 5, (0, 1, 2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Scaler:
    """Standardization fitted on training rows only."""

    def __init__(self, x):
        x = np.asarray(x, np.float64)
        std = x.std(0)
        self.mean, self.std = x.mean(0), np.where(std < 1e-8, 1.0, std)

    def __call__(self, x):
        return ((np.asarray(x, np.float64) - self.mean) / self.std).astype(np.float32)


def network(dim, seed):
    torch.manual_seed(seed)
    nn = torch.nn
    return nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))


@torch.inference_mode()
def predict(net, x):
    net.eval()
    return net(torch.as_tensor(x, device=DEVICE))[:, 0].double().cpu().numpy()


def train(x, y, seed, lr, weight_decay, epochs, held_out=None):
    """x is already standardized. With `held_out` = (x, y), training stops early on its AP."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    net = network(x.shape[1], seed).to(DEVICE)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    order = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(x, device=DEVICE)
    y = torch.as_tensor(np.asarray(y, np.float32), device=DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss = torch.nn.BCEWithLogitsLoss()
    best_ap, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        shuffled = torch.randperm(len(x), generator=order).to(DEVICE)
        for i in range(0, len(x), BATCH):
            b = shuffled[i:i + BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss(net(x[b])[:, 0], y[b]).backward()
            optimizer.step()
        if held_out is not None:
            ap = average_precision(held_out[1], predict(net, held_out[0]))
            if ap > best_ap:
                best_ap, best_epoch, best_state = ap, epoch, copy.deepcopy(net.state_dict())
            if epoch - best_epoch >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best_ap, best_epoch


def choose(results):
    """Setting with the highest mean AP over folds; ties take more weight decay, then a lower learning rate."""
    mean = {k: float(np.mean([ap for ap, _ in v])) for k, v in results.items()}
    lr, wd = max(mean, key=lambda k: (mean[k], k[1], -k[0]))
    return dict(lr=lr, weight_decay=wd, epochs=int(np.median([e for _, e in results[lr, wd]])), cv_ap=mean[lr, wd])


def cross_validate(x, y, fold, folds=range(FOLDS)):
    """Learning rate, weight decay, and number of epochs from grouped folds of the training videos."""
    results = {k: [] for k in GRID}
    for f in folds:
        fit, out = fold != f, fold == f
        scaler = Scaler(x[fit])
        a, b = scaler(x[fit]), scaler(x[out])
        for lr, wd in GRID:
            _, ap, epoch = train(a, y[fit], 0, lr, wd, MAX_EPOCHS, (b, y[out]))
            results[lr, wd].append((ap, epoch))
    return choose(results)


def fit(x, y, seed, setting):
    """Final model on all given rows, with a fixed number of epochs."""
    scaler = Scaler(x)
    net, *_ = train(scaler(x), y, seed, setting["lr"], setting["weight_decay"], setting["epochs"])
    return lambda new: predict(net, scaler(new)), net, scaler
