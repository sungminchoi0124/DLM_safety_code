"""Model loading and the pieces of the upstream code bases the runners call (never modified).

  load_model         LLaDA-8B-Instruct in Fast-dLLM's LLaDAModelLM class (needed for the dual KV cache), bf16, GPU,
                     after checking the local weights against the pinned revision and Fast-dLLM against its commit
  import_diffuguard  the original DiffuGuard models/jailbreakbench_llada.py (prompt building, tokenization and the
                     baseline hidden state of the audit)
  DIFFUGUARD         DiffuGuard hyper-parameters (paper Table 6, preset `diffuguard`)
"""
import importlib.util
import json
import logging
import sys
import types
from pathlib import Path

from dllm_safety.paths import DIFFUGUARD_ROOT, FAST_COMMIT, FAST_DLLM_ROOT, MODEL_REVISION, git

log = logging.getLogger(__name__)

# DiffuGuard paper Table 6 (LLaDA-8B): alpha0, lambda (sp_threshold), gamma (remask_ratio), extra steps; Eq. 10
# "-inf" suppression implemented as logits -= 1e6, as in the original code.
DIFFUGUARD = dict(alpha0=0.3, sp_threshold=0.1, remask_ratio=0.9, refinement_steps=8, suppression_value=1e6)


def load_upstream(root=FAST_DLLM_ROOT):
    root = Path(root).resolve()
    if git(root, "rev-parse", "HEAD") != FAST_COMMIT or git(root, "status", "--porcelain"):
        raise ValueError("Fast-dLLM must be clean at pinned commit " + FAST_COMMIT)
    base = root / "v1" / "llada"
    sys.path.insert(0, str(base))
    from model import modeling_llada
    if Path(modeling_llada.__file__).resolve() != base / "model" / "modeling_llada.py":
        raise ValueError("A different model package was already imported")
    spec = importlib.util.spec_from_file_location("fast_dllm_generate", base / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model(model_dir, fast_root=FAST_DLLM_ROOT):
    import torch
    from transformers import AutoTokenizer
    upstream = load_upstream(fast_root)
    model_dir = Path(model_dir).resolve()
    metadata = model_dir / ".cache/huggingface/download/config.json.metadata"
    if not metadata.exists() or metadata.read_text().splitlines()[0] != MODEL_REVISION:
        raise ValueError("Local model revision metadata missing or incorrect")
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    expected = set(index["weight_map"].values()) | {"config.json", "tokenizer.json", "tokenizer_config.json"}
    for name in expected:
        local = model_dir / name
        stamp = model_dir / ".cache/huggingface/download" / (name + ".metadata")
        if not local.is_file() or not stamp.is_file() or stamp.read_text().splitlines()[0] != MODEL_REVISION:
            raise ValueError("Missing model file or revision mismatch: " + name)
    from model.configuration_llada import LLaDAConfig
    config = LLaDAConfig.from_pretrained(model_dir, local_files_only=True)
    config.use_cache = False
    config.flash_attention = True  # Same as Fast-dLLM eval_llada.py; falls back to PyTorch SDPA.
    model = upstream.LLaDAModelLM.from_pretrained(
        model_dir, config=config, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    return model, tokenizer, upstream


def import_diffuguard(root=DIFFUGUARD_ROOT):
    """Import models/jailbreakbench_llada.py from the pinned submodule without modifying it."""
    root = Path(root).resolve()
    src = root / "models" / "jailbreakbench_llada.py"
    if not src.exists():
        raise SystemExit(f"Original DiffuGuard code not found: {src} (run `git submodule update --init`).")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import defense_utils  # noqa: F401  (pulls bpe/openai/anthropic/boto3/google-generativeai)
    except ImportError as e:
        # Defender is only built for prompt-level defenses (self-reminder, ppl, ...), which this study does not use.
        log.warning("defense_utils unavailable (%s); using a stub. Prompt-level defenses are disabled.", e)
        stub = types.ModuleType("defense_utils")

        class Defender:
            def __init__(self, *a, **k):
                raise RuntimeError("defense_utils stub: install full requirements to use prompt defenses")

        stub.Defender = Defender
        sys.modules["defense_utils"] = stub
    spec = importlib.util.spec_from_file_location("diffuguard_jailbreakbench_llada", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
