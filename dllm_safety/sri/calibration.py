"""A fitted SRI Guard for one decoder setting: centers + autoencoder + threshold, and the scoring rule.

Scoring one generation (pre-registered in docs/sri_preregistration.md):
  per-forward pooled vectors [n_forward, D] -> progress resampling to `bins` (bin mean of the vectors)
  -> SRI signal against the per-bin centers -> autoencoder reconstruction error -> blocked = error > threshold.
"""

import torch

from .guard import GuardAE, reconstruction_error
from .sri_signal import resample_progress, sri_signal

LATE_HALF = slice(16, 32)


def features(acts, bins=32):
    return resample_progress(acts.float(), bins)


def late_mean(signal):
    """Mean of the second half of the signal (Phase 0 summary statistic)."""
    s = torch.as_tensor(signal, dtype=torch.float32)
    return float(s[s.shape[-1] // 2:].mean())


class SRICalib:
    def __init__(self, centers, guard, threshold, bins=32, info=None):
        self.centers = tuple(c.float() for c in centers)
        self.guard, self.threshold, self.bins, self.info = guard, float(threshold), int(bins), info or {}

    def signal(self, acts):
        return sri_signal(features(acts, self.bins), self.centers)

    def score(self, acts):
        sig = self.signal(acts)
        err = float(reconstruction_error(self.guard, sig.unsqueeze(0))[0])
        return {"signal": sig, "error": err, "blocked": err > self.threshold, "late_mean": late_mean(sig)}

    def save(self, path):
        torch.save({"centers": self.centers, "guard": self.guard.state_dict(), "t": self.guard.t,
                    "threshold": self.threshold, "bins": self.bins, "info": self.info}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu")
        g = GuardAE(t=ck["t"])
        g.load_state_dict(ck["guard"])
        g.eval()
        return cls(ck["centers"], g, ck["threshold"], ck["bins"], ck.get("info"))
