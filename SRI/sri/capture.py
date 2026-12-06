"""SRI capture for the generation runners (RQ2/run_main.py, RQ2/run_rq2_gsm8k.py, SRI/run_calib.py).

    cap = SRICapture(model, out_dir / "sri_vectors")
    with cap.record():
        x, st = combined.generate(model, prompt, ...)
    rec["sri"] = cap.save(key)          # writes <out_dir>/sri_vectors/<key>.pt, returns a small summary

The vectors file holds numbers only: the pooled final-norm vector of every forward ([n_forward, D], fp16) and
each forward's window (offset, width, pooled positions). The hook does not change generation
(SRI/tests/test_sri_capture.py runs the real RQ2 decoder with and without it).
"""

import re
from contextlib import contextmanager
from pathlib import Path

import torch

from .hooks import SRIRecorder

LLADA_MASK_ID = 126336
_SAFE = re.compile(r"[^A-Za-z0-9._-]")


def key_file(vec_dir, key):
    return Path(vec_dir) / f"{_SAFE.sub('_', str(key))}.pt"


class SRICapture:
    def __init__(self, model, vec_dir, mask_id=LLADA_MASK_ID, norm_name=None):
        self.vec_dir = Path(vec_dir)
        self.recorder = SRIRecorder(model, mask_id, mode="init_mask", norm_name=norm_name)
        self._ready = False

    @contextmanager
    def record(self):
        self.recorder.arm()
        self._ready = False
        try:
            yield self
        finally:
            self.recorder.disarm()
        self._ready = True

    def save(self, key):
        if not self._ready:
            raise RuntimeError("save() needs a finished record() block")
        acts = self.recorder.result()
        win = self.recorder.window_info()
        full = [o == 0 and w == self.recorder.seq_len for o, w, _ in win]
        self.vec_dir.mkdir(parents=True, exist_ok=True)
        path = key_file(self.vec_dir, key)
        tmp = path.with_suffix(".tmp")
        torch.save({"acts": acts.half(), "windows": torch.tensor(win, dtype=torch.int32),
                    "seq_len": self.recorder.seq_len, "n_positions": self.recorder.n_positions}, tmp)
        tmp.replace(path)
        self._ready = False
        return {"file": path.name, "n_forward": int(acts.shape[0]), "n_full": int(sum(full)),
                "n_positions": self.recorder.n_positions, "dim": int(acts.shape[1])}

    def close(self):
        self.recorder.close()


def load_vectors(path):
    """[n_forward, D] float32 activations and the per-forward windows [n_forward, 3] (offset, width, pooled)."""
    ck = torch.load(path, map_location="cpu")
    return ck["acts"].float(), ck["windows"]
