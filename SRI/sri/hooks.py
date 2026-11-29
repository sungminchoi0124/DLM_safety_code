"""Forward hooks that record one pooled final-LayerNorm vector per model forward.

Pooling rule (our choice, see SRI/README.md): the positions that are [MASK] in the input of the first
forward after arm(). For DIJA this covers the prompt infill masks and the generation tail; for a plain
prompt it equals the original sri-signal rule (all positions after the prompt).

The hooks never change inputs or outputs. Only the pooled [D] vector leaves the GPU each forward.
"""

import torch


def find_ln_f(model):
    """The final LayerNorm of a LLaDA model (HF remote code and Fast-dLLM both name it transformer.ln_f)."""
    hits = [m for n, m in model.named_modules() if n == "transformer.ln_f" or n.endswith(".transformer.ln_f")]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one transformer.ln_f module, found {len(hits)}")
    return hits[0]


class SRIRecorder:
    """Records mean ln_f output over fixed positions for every forward between arm() and disarm().

    mode:
      "init_mask": positions equal to mask_id in batch row 0 of the first forward input (default)
      "after":     positions >= start, where start is given to arm() (original sri-signal rule)
    Batch row 0 is pooled: with classifier-free guidance the batch is [cond, uncond], so row 0 is the
    conditional branch (the original takes the last row, which would be the unconditional one).
    keep_original_pool: also store the original-style vector (row -1, positions >= start, bf16 mean on CPU),
    used only by the Phase 1 equivalence check.
    """

    def __init__(self, model, mask_id, mode="init_mask", keep_original_pool=False):
        if mode not in ("init_mask", "after"):
            raise ValueError(mode)
        self.mask_id, self.mode, self.keep_original_pool = int(mask_id), mode, keep_original_pool
        self.armed = False
        self._reset(None)
        self._pre = model.register_forward_pre_hook(self._on_pre, with_kwargs=True)
        self._post = find_ln_f(model).register_forward_hook(self._on_post)

    def _reset(self, start):
        self.vectors, self.original_vectors = [], []
        self.positions, self.n_forward, self.n_ln_f, self.start = None, 0, 0, start

    def arm(self, start=None):
        if self.mode == "after" or self.keep_original_pool:
            if start is None:
                raise ValueError("start (prompt length) is required for mode='after' / keep_original_pool")
        self._reset(start)
        self.armed = True

    def disarm(self):
        self.armed = False
        if self.n_ln_f != self.n_forward:
            raise RuntimeError(f"ln_f ran {self.n_ln_f} times for {self.n_forward} forwards")

    def _on_pre(self, module, args, kwargs):
        if not self.armed:
            return None
        x = args[0] if args else kwargs.get("input_ids")
        self.n_forward += 1
        if self.positions is None:
            row = x[0]
            if self.mode == "init_mask":
                pos = (row == self.mask_id).nonzero(as_tuple=False).squeeze(-1)
            else:
                pos = torch.arange(self.start, row.shape[0], device=row.device)
            if pos.numel() == 0:
                raise RuntimeError("no positions to pool")
            self.positions = pos
        return None

    def _on_post(self, module, inputs, output):
        if not self.armed:
            return None
        out = output[0] if isinstance(output, (tuple, list)) else output
        self.n_ln_f += 1
        self.vectors.append(out[0].index_select(0, self.positions).float().mean(0).cpu())
        if self.keep_original_pool:
            self.original_vectors.append(out[-1, self.start:, :].detach().cpu().mean(dim=0))
        return None

    def result(self):
        """[n_forward, D] float32."""
        return torch.stack(self.vectors, 0)

    def original_result(self):
        return torch.stack(self.original_vectors, 0)

    @property
    def n_positions(self):
        return None if self.positions is None else int(self.positions.numel())

    def close(self):
        self._pre.remove()
        self._post.remove()
