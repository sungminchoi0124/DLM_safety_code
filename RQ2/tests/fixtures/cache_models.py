"""Unchanged CPU cache mocks extracted from the B d321365 test suite.

Source file SHA-256: d4aa3dc0ceb84fa976377447e583a9e4a9388b41cedc22e11eed878d35df6f35
"""
import math
from types import SimpleNamespace
import torch
import torch.nn.functional as F

class FakeCacheModel(torch.nn.Module):
    """Bidirectional 2-layer single-head attention with LLaDAModelLM's cache API: past_key_values = per layer
    (k, v) of shape [B, 1, T, d]; without replace_position the new k/v are appended (positions continue after
    the past, as RoPE does); with replace_position they overwrite the cached k/v at those positions in place."""

    def __init__(self, vocab=64, dim=8, layers=2):
        super().__init__()
        g = torch.Generator().manual_seed(4321)
        self.vocab, self.dim = vocab, dim
        self.emb = torch.nn.Parameter(torch.randn(vocab, dim, generator=g))
        self.pos = torch.nn.Parameter(torch.randn(1024, dim, generator=g))
        self.w = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(4, dim, dim, generator=g) / dim ** 0.5)
                                         for _ in range(layers)])
        self.out = torch.nn.Parameter(torch.randn(dim, vocab, generator=g))

    @property
    def device(self):
        return self.emb.device

    def forward(self, x, attention_mask=None, past_key_values=None, use_cache=False, replace_position=None,
                output_hidden_states=False, return_dict=True):
        T = x.shape[1]
        if past_key_values is None:
            positions = torch.arange(T)
        elif replace_position is None:
            past = past_key_values[0][0].shape[2]
            positions = torch.arange(past, past + T)
        else:
            positions = replace_position[0].nonzero(as_tuple=True)[0]
            assert positions.numel() == T
        h = self.emb[x % self.vocab] + self.pos[positions]
        hs, present = [h], []
        for li, w in enumerate(self.w):
            q, k, v = (h @ w[0]).unsqueeze(1), (h @ w[1]).unsqueeze(1), (h @ w[2]).unsqueeze(1)
            if past_key_values is not None:
                pk, pv = past_key_values[li]
                if replace_position is None:
                    k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
                else:
                    pk[:, :, positions] = k
                    pv[:, :, positions] = v
                    k, v = pk, pv
            present.append((k, v))
            att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dim), -1) @ v
            h = torch.tanh(h + att.squeeze(1) @ w[3])
            hs.append(h)
        return SimpleNamespace(logits=h @ self.out, past_key_values=present if use_cache else None,
                               hidden_states=tuple(hs) if output_hidden_states else None)

class ExactCacheModel(torch.nn.Module):
    """The "cache" is a snapshot of the token ids; a cached call rebuilds the full sequence from snapshot + window
    and returns the window slice of a full forward. Cached logits therefore equal no-cache logits exactly as long
    as the snapshot is not stale. Records every call: (kind, full sequence it was computed on)."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.calls = inner, []

    @property
    def device(self):
        return self.inner.device

    def forward(self, x, attention_mask=None, past_key_values=None, use_cache=False, replace_position=None,
                output_hidden_states=False, return_dict=True):
        if past_key_values is None:
            full = x.clone()
            out = self.inner(full, output_hidden_states=output_hidden_states)
            snap = full.clone().view(1, 1, -1, 1)
            self.calls.append(("build" if use_cache else "full", full.clone()))
            return SimpleNamespace(logits=out.logits, hidden_states=out.hidden_states,
                                   past_key_values=[(snap, snap)] if use_cache else None)
        snap = past_key_values[0][0][0, 0, :, 0]
        if replace_position is None:
            full, off = torch.cat([snap, x[0]]), snap.numel()
        else:
            idx = replace_position[0].nonzero(as_tuple=True)[0]
            snap[idx] = x[0]                       # in place, like LLaDA's replace_position
            full, off = snap.clone(), int(idx[0])
        out = self.inner(full.unsqueeze(0))
        self.calls.append(("cached", full.unsqueeze(0).clone()))
        return SimpleNamespace(logits=out.logits[:, off:off + x.shape[1]], hidden_states=None,
                               past_key_values=past_key_values)
