"""CPU fixtures: fake LLaDA model / tokenizer (tests/fake_models.py) and the real Fast-dLLM generate.py.

    PYTHONUTF8=1 python -m pytest -q tests
The decoder tests compare against the pinned upstream code in third_party/ (git submodule update --init).
"""
import os
import sys
import types
from pathlib import Path

import pytest

from dllm_safety.paths import DIFFUGUARD_ROOT, FAST_DLLM_ROOT
from tests.fake_models import MASK_ID, FakeModel, FakeTokenizer  # noqa: F401  (re-exported for the tests)

DG_ROOT = DIFFUGUARD_ROOT


@pytest.fixture
def fake_model():
    return FakeModel().eval()


@pytest.fixture
def fake_tokenizer():
    return FakeTokenizer()


@pytest.fixture(scope="session")
def fast_dllm():
    """The real Fast-dLLM v1/llada/generate.py of the pinned checkout (third_party/Fast-dLLM or FAST_DLLM_ROOT)."""
    root = Path(os.environ.get("FAST_DLLM_ROOT") or FAST_DLLM_ROOT)
    src = root / "v1" / "llada" / "generate.py"
    if not src.exists():
        pytest.skip("Fast-dLLM checkout missing (git submodule update --init third_party/Fast-dLLM)")
    pytest.importorskip("transformers")              # generate.py imports it at the top
    sys.modules.setdefault("model", types.ModuleType("model"))
    stub = types.ModuleType("model.modeling_llada")
    stub.LLaDAModelLM = object
    sys.modules.setdefault("model.modeling_llada", stub)
    mod = types.ModuleType("fast_dllm_generate")
    exec(compile(src.read_text(encoding="utf-8"), str(src), "exec"), mod.__dict__)
    return mod
