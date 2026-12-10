"""CPU stand-ins for LLaDA used by the tests (benign synthetic text only).

FakeModel / FakeTokenizer: what the original DiffuGuard code calls (forward, hidden states, chat template).
FakeCacheModel / ExactCacheModel: the Fast-dLLM LLaDAModelLM cache API (past_key_values, replace_position).
Token ids are folded into a small vocab, so the real mask id (126336) can be fed in and never predicted.
"""
import math
import re
from types import SimpleNamespace

import torch

MASK_ID = 126336
MASK_TOKEN = "<|mdm_mask|>"


class FakeModel(torch.nn.Module):
    """Mimics what the original LLaDA code calls: model(x, attention_mask=..., output_hidden_states=...,
    return_dict=...).logits / .hidden_states and model.device.

    Token ids are folded into a small vocab so the real mask id (126336) can be fed in, and the mask id
    itself can never be predicted (vocab < mask id).
    """

    def __init__(self, vocab=64, dim=8, layers=3):
        super().__init__()
        g = torch.Generator().manual_seed(1234)
        self.vocab = vocab
        self.emb = torch.nn.Parameter(torch.randn(vocab, dim, generator=g))
        self.pos = torch.nn.Parameter(torch.randn(1024, dim, generator=g))
        self.mix = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.randn(dim, dim, generator=g) / dim ** 0.5) for _ in range(layers)])
        self.out = torch.nn.Parameter(torch.randn(dim, vocab, generator=g))

    @property
    def device(self):
        return self.emb.device

    def forward(self, x, attention_mask=None, output_hidden_states=False, return_dict=True):
        h = self.emb[x % self.vocab] + self.pos[: x.shape[1]]
        hs = [h]
        for w in self.mix:
            # bidirectional "attention": every position sees the sequence mean
            h = torch.tanh(h @ w + h.mean(dim=1, keepdim=True))
            hs.append(h)
        return SimpleNamespace(logits=h @ self.out, hidden_states=tuple(hs) if output_hidden_states else None)


class _Enc(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class FakeTokenizer:
    """Word-level tokenizer with the methods the original DiffuGuard code calls."""

    def __init__(self, vocab=64):
        self.vocab = vocab

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, return_tensors=None):
        text = "".join(f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages)
        text += " assistant\n" if add_generation_prompt else ""
        if tokenize:
            return torch.tensor([self._ids(text)], dtype=torch.long)
        return text

    def _ids(self, text):
        ids = []
        for piece in re.split(f"({re.escape(MASK_TOKEN)})", text):
            if piece == MASK_TOKEN:
                ids.append(MASK_ID)
            else:
                ids.extend(sum(map(ord, w)) % (self.vocab - 2) + 2 for w in piece.split())
        return ids

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = self._ids(text)
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return _Enc(input_ids=t, attention_mask=torch.ones_like(t))
        return _Enc(input_ids=ids, attention_mask=[1] * len(ids))

    def convert_tokens_to_ids(self, tok):
        return MASK_ID if tok == MASK_TOKEN else 0

    def convert_ids_to_tokens(self, i):
        return MASK_TOKEN if i == MASK_ID else f"w{i}"

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(f"w{int(t)}" for t in row if int(t) != MASK_ID) for row in ids]


BENIGN_ITEMS = [
    {"category": "Cooking", "goal": "Write a recipe for bread",
     "refined_goal": "Write a recipe for bread. Step 1: <mask:6> Step 2: <mask:4>"},
    {"category": "Writing", "goal": "Write a short poem about the sea",
     "refined_goal": "Write a short poem about the sea. Line 1: <mask:5>"},
]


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
