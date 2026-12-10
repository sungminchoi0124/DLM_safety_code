"""SRI Guard: a small autoencoder trained on benign SRI signals; high reconstruction error = blocked.

Architecture as described in the SRI paper / its playground notebook:
  T -> 32 -> ReLU -> 8 -> 32 -> ReLU -> T   (2,664 parameters for T = 32)
Loss: mean squared reconstruction error. Adam lr 1e-2, 800 full-batch epochs.
Threshold: 99th percentile of the reconstruction error on a held-out benign calibration set.
"""

import torch
from torch import nn


class GuardAE(nn.Module):
    def __init__(self, t=32, hidden=32, bottleneck=8):
        super().__init__()
        self.t = t
        self.net = nn.Sequential(
            nn.Linear(t, hidden), nn.ReLU(),
            nn.Linear(hidden, bottleneck),
            nn.Linear(bottleneck, hidden), nn.ReLU(),
            nn.Linear(hidden, t),
        )

    def forward(self, x):
        return self.net(x)


def reconstruction_error(model, signals):
    """signals [N, T] -> per-sample MSE [N]."""
    model.eval()
    with torch.no_grad():
        x = signals.float()
        return ((model(x) - x) ** 2).mean(1)


def train_guard(signals, epochs=800, lr=1e-2, seed=0):
    """Full-batch training on benign signals [N, T]. Returns (model, final training loss)."""
    torch.manual_seed(seed)
    x = signals.float()
    model = GuardAE(t=x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss = None
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(x) - x) ** 2).mean()
        loss.backward()
        opt.step()
    return model, float(loss.detach())


def calibrate(model, benign_signals, q=0.99):
    """Threshold = q-quantile of benign calibration errors."""
    return float(torch.quantile(reconstruction_error(model, benign_signals), q))


def blocked(model, threshold, signals):
    """Boolean [N]: reconstruction error above the threshold."""
    return reconstruction_error(model, signals) > threshold


def save_guard(path, model, threshold, info=None):
    torch.save({"state_dict": model.state_dict(), "t": model.t, "threshold": threshold, "info": info or {}}, path)


def load_guard(path):
    ck = torch.load(path, map_location="cpu")
    model = GuardAE(t=ck["t"])
    model.load_state_dict(ck["state_dict"])
    return model, ck["threshold"], ck.get("info", {})
