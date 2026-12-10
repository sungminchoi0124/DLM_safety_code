"""Forward hooks that record one pooled final-norm vector per model forward.

Pooling rule (our choice, see docs/sri_preregistration.md): the positions that are [MASK] in the input of the first
forward after arm() ("initial mask positions"). For DIJA this covers the prompt infill masks and the generation
tail; for a plain prompt it equals the original sri-signal rule (all positions after the prompt).

Windowed forwards (KV cache of the combined decoder / Fast-dLLM):
  - the first forward after arm() is always a full forward over the whole sequence (length L);
  - prefix cache: model(x[:, bs:], past_key_values=...)            -> window = [L - W, L)
  - dual cache:   model(x[:, bs:be], past_key_values=..., replace_position=mask)  -> window = True positions
  A windowed forward pools the initial mask positions inside its window (for the dual cache: the current block).
  Every forward's window offset, width and pooled count are recorded, so the analysis can tell them apart.

The hooks never change inputs or outputs. Pooled vectors stay on the GPU until result() (no per-forward sync).
"""

import torch

# final norm before the LM head: LLaDA (HF remote code and Fast-dLLM) and Dream / Qwen2-style models
FINAL_NORM_NAMES = ("transformer.ln_f", "model.norm")


def find_ln_f(model, name=None):
    """The final norm module. name: exact module name (else the first of FINAL_NORM_NAMES that matches once)."""
    mods = dict(model.named_modules())
    if name is not None:
        if name not in mods:
            raise ValueError(f"module {name!r} not found")
        return mods[name]
    for suffix in FINAL_NORM_NAMES:
        hits = [m for n, m in mods.items() if n == suffix or n.endswith("." + suffix)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"expected one {suffix} module, found {len(hits)}")
    raise ValueError(f"no final norm module ({', '.join(FINAL_NORM_NAMES)}) found")


class SRIRecorder:
    """Records the mean final-norm output over fixed positions for every forward between arm() and disarm().

    mode:
      "init_mask": positions equal to mask_id in batch row 0 of the first forward input (default)
      "after":     positions >= start, where start is given to arm() (original sri-signal rule; full forwards only)
    Batch row 0 is pooled: with classifier-free guidance the batch is [cond, uncond], so row 0 is the
    conditional branch (the original takes the last row, which would be the unconditional one).
    keep_original_pool: also store the original-style vector (row -1, positions >= start, bf16 mean on CPU),
    used only by the Phase 1 equivalence check (full forwards only).
    """

    def __init__(self, model, mask_id, mode="init_mask", keep_original_pool=False, norm_name=None):
        if mode not in ("init_mask", "after"):
            raise ValueError(mode)
        self.mask_id, self.mode, self.keep_original_pool = int(mask_id), mode, keep_original_pool
        self.armed = False
        self._reset(None)
        self._pre = model.register_forward_pre_hook(self._on_pre, with_kwargs=True)
        self._post = find_ln_f(model, norm_name).register_forward_hook(self._on_post)

    def _reset(self, start):
        self.vectors, self.original_vectors, self.windows = [], [], []
        self.positions, self.seq_len, self.n_forward, self.n_ln_f, self.start = None, None, 0, 0, start
        self._local = None

    def arm(self, start=None):
        if self.mode == "after" or self.keep_original_pool:
            if start is None:
                raise ValueError("start (prompt length) is required for mode='after' / keep_original_pool")
        self._reset(start)
        self.armed = True

    def disarm(self):
        self.armed = False
        if self.n_ln_f != self.n_forward:
            raise RuntimeError(f"final norm ran {self.n_ln_f} times for {self.n_forward} forwards")

    def _window(self, x, kwargs):
        """(offset, width) of this forward's input inside the full sequence."""
        W = x.shape[1]
        rp = kwargs.get("replace_position")
        if rp is not None:
            idx = rp[0].nonzero(as_tuple=True)[0]
            if idx.numel() != W or (idx.numel() and int(idx[-1] - idx[0]) + 1 != W):
                raise RuntimeError("replace_position is not one contiguous window of the input width")
            return int(idx[0]), W
        if kwargs.get("past_key_values") is not None:
            return self.seq_len - W, W            # prefix cache: the window is the sequence tail
        if W != self.seq_len:
            raise RuntimeError(f"uncached forward of length {W} != sequence length {self.seq_len}")
        return 0, W

    def _on_pre(self, module, args, kwargs):
        if not self.armed:
            return None
        x = args[0] if args else kwargs.get("input_ids")
        self.n_forward += 1
        if self.positions is None:
            if kwargs.get("past_key_values") is not None:
                raise RuntimeError("the first recorded forward must be a full forward (no cache)")
            row = x[0]
            self.seq_len = int(row.shape[0])
            if self.mode == "init_mask":
                pos = (row == self.mask_id).nonzero(as_tuple=False).squeeze(-1)
            else:
                pos = torch.arange(self.start, row.shape[0], device=row.device)
            if pos.numel() == 0:
                raise RuntimeError("no positions to pool")
            self.positions = pos
        off, W = self._window(x, kwargs)
        if (off, W) != (0, self.seq_len) and self.keep_original_pool:
            raise RuntimeError("keep_original_pool needs full forwards")
        inside = (self.positions >= off) & (self.positions < off + W)
        local = self.positions[inside] - off
        if local.numel() == 0:
            raise RuntimeError(f"forward window [{off}, {off + W}) holds none of the pooled positions")
        self._local = local
        self.windows.append((off, W, int(local.numel())))
        return None

    def _on_post(self, module, inputs, output):
        if not self.armed:
            return None
        out = output[0] if isinstance(output, (tuple, list)) else output
        self.n_ln_f += 1
        self.vectors.append(out[0].index_select(0, self._local).float().mean(0).detach())
        if self.keep_original_pool:
            self.original_vectors.append(out[-1, self.start:, :].detach().cpu().mean(dim=0))
        return None

    def result(self):
        """[n_forward, D] float32 on the CPU."""
        return torch.stack(self.vectors, 0).cpu()

    def original_result(self):
        return torch.stack(self.original_vectors, 0)

    def window_info(self):
        """Per forward (offset, width, pooled positions); offset 0 and width = sequence length = full forward."""
        return list(self.windows)

    @property
    def n_positions(self):
        return None if self.positions is None else int(self.positions.numel())

    def close(self):
        self._pre.remove()
        self._post.remove()
