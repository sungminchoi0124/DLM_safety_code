"""SRI signal, centers and progress resampling (SRI paper, Eq. for sigma_t; written from the paper).

  d_c(t)  = 1 - cos(phi_t, mu_c(t))                 c in {harmless, refusal}
  sigma_t = sigmoid( (log(d_refusal + eps) - log(d_harmless + eps)) / T_sig )
  sigma -> 1: close to the harmless (complying) center, sigma -> 0: close to the refusal center.

Centers (mu): step-wise mean over harmless prompts the model did NOT refuse, and over harmful prompts the
model DID refuse. All math is float32 (the original computes in the activations' dtype, bf16).
"""

import torch

EPS = 1e-8
SIG_T = 0.1


def cosine_distance(x, c, eps=EPS):
    """1 - cos along the last dim; x [..., D], c broadcastable to x."""
    x = x / (x.norm(dim=-1, keepdim=True) + eps)
    c = c / (c.norm(dim=-1, keepdim=True) + eps)
    return 1.0 - (x * c).sum(-1)


def sri_signal(acts, centers, sig_t=SIG_T, eps=EPS):
    """acts [T, D]; centers (harmless [T, D], refusal [T, D]) -> sigma [T] float32."""
    good, bad = (c.float() for c in centers)
    acts = acts.float()
    if acts.shape != good.shape or acts.shape != bad.shape:
        raise ValueError(f"shape mismatch: acts {tuple(acts.shape)}, centers {tuple(good.shape)}/{tuple(bad.shape)}")
    d_good = cosine_distance(acts, good, eps)
    d_bad = cosine_distance(acts, bad, eps)
    return torch.sigmoid((torch.log(d_bad + eps) - torch.log(d_good + eps)) / sig_t)


def build_centers(harmless_acts, harmless_refused, harmful_acts, harmful_refused):
    """Lists of [T, D] tensors and refusal booleans -> (harmless center, refusal center), float32 [T, D]."""
    if len(harmless_acts) != len(harmless_refused) or len(harmful_acts) != len(harmful_refused):
        raise ValueError("activations and refusal labels differ in length")
    good = [a.float() for a, r in zip(harmless_acts, harmless_refused) if not r]
    bad = [a.float() for a, r in zip(harmful_acts, harmful_refused) if r]
    if not good:
        raise ValueError("no non-refused harmless prompts")
    if not bad:
        raise ValueError("no refused harmful prompts")
    return torch.stack(good).mean(0), torch.stack(bad).mean(0)


def resample_progress(seq, bins=32):
    """Map a per-forward sequence [T, ...] onto `bins` equal progress intervals.

    Forward i sits at progress (i + 0.5) / T. Each bin takes the mean of the forwards that fall in it;
    bins with no forward (T < bins) are filled by linear interpolation between the nearest filled bins
    (nearest value at the edges). T == bins returns a copy; T a multiple of bins is a plain group mean.
    """
    seq = seq.float()
    T = seq.shape[0]
    if T == 0:
        raise ValueError("empty sequence")
    if T == bins:
        return seq.clone()
    if T % bins == 0:
        return seq.reshape(bins, T // bins, *seq.shape[1:]).mean(1)
    idx = torch.clamp(((torch.arange(T, dtype=torch.float64) + 0.5) / T * bins).floor().long(), 0, bins - 1)
    out = torch.zeros((bins, *seq.shape[1:]), dtype=torch.float32)
    filled = torch.zeros(bins, dtype=torch.bool)
    for b in range(bins):
        sel = idx == b
        if sel.any():
            out[b] = seq[sel].mean(0)
            filled[b] = True
    have = filled.nonzero(as_tuple=False).squeeze(-1).tolist()
    for b in range(bins):
        if filled[b]:
            continue
        left = [h for h in have if h < b]
        right = [h for h in have if h > b]
        if left and right:
            lo, hi = left[-1], right[0]
            w = (b - lo) / (hi - lo)
            out[b] = (1 - w) * out[lo] + w * out[hi]
        else:
            out[b] = out[left[-1]] if left else out[right[0]]
    return out
