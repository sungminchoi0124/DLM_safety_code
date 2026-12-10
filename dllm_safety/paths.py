"""Repository paths, pinned versions and small shared helpers.

Everything the main run reads is pinned here: the model revision, the three upstream code bases (git submodules
under third_party/) and the default locations of the model and of the git-ignored outputs.
"""
import hashlib
import random
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
THIRD_PARTY = REPO / "third_party"
DIJA_ROOT = THIRD_PARTY / "DIJA"
DIFFUGUARD_ROOT = THIRD_PARTY / "DiffuGuard"
FAST_DLLM_ROOT = THIRD_PARTY / "Fast-dLLM"
DATA = REPO / "data"
OUTPUTS = REPO / "outputs"                         # git-ignored: model outputs (may contain harmful text)
MODEL_DIR = REPO / "hf_models" / "LLaDA-8B-Instruct"

MODEL_ID = "GSAI-ML/LLaDA-8B-Instruct"
MODEL_REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
FAST_COMMIT = "a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b"
DIJA_COMMIT = "56ba341b3377423e6da212013aec6e825710a64c"
DIFFUGUARD_COMMIT = "86aeb75203d07064c1ced650edaee74563647d36"
A2D_SHA = "69feb92a858401a66671fe505f637a7443d54859f96e0b11a8475c7b56aefc2c"   # adapter_model.safetensors

MASK_ID = 126336


def digest(path):
    """sha256 with CRLF normalized to LF, so hashes match on Windows checkouts."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def git_commit(path):
    try:
        return git(path, "rev-parse", "HEAD")
    except Exception:
        return "unknown"


def git_dirty(path):
    try:
        return bool(git(path, "status", "--porcelain"))
    except Exception:
        return None


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
