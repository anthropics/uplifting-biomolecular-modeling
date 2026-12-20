"""Format and write status lines, such as the KERNELS line of library versions and settings.

The handling of LAYERNORM_TYPE follows Protenix's primitives.py:49-51.

Import torch only inside functions, since mode `off` imports this module before checking its environment.
"""

import importlib.util
import os
import sys
from typing import Dict, Optional, Tuple

FUSED_CLASS = "protenix.model.layer_norm.layer_norm.FusedLayerNorm"
PLAIN_CLASS = "protenix.openfold_local.model.primitives.OpenFoldLayerNorm"
LAYERNORM_ENV = "LAYERNORM_TYPE"
FAST_LAYERNORM = "fast_layernorm"  # Value of LAYERNORM_TYPE that selects FUSED_CLASS.
ABSENT, UNSET, NA, NONE = "absent", "unset", "n/a", "none"
KERNELS = "KERNELS"
FRESH = "\n"  # Prefix a newline so partial progress-bar output cannot join the line.


def emit(text: str, stream=None) -> str:
    """Write `text` on its own line and flush, to stderr by default."""
    s = sys.stderr if stream is None else stream
    s.write(f"{FRESH}{text}\n")
    s.flush()
    return text


def _value(v) -> str:
    if v is None:
        return NONE
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (list, tuple, set, frozenset)):
        s = ",".join(_value(x) for x in v)
    else:
        s = str(v)
    s = "_".join(s.split())  # Replace whitespace in values, since it separates tokens.
    return s if s else NONE


def kv(**fields) -> str:
    return " ".join(f"{k}={_value(v)}" for k, v in fields.items())


def body(tag: str, **fields) -> str:
    text = kv(**fields)
    return f"{tag} {text}" if text else tag


def kernels(facts: Dict[str, object]) -> str:
    return body(KERNELS, **facts)


def batch_facts(n_sample: int, chunk, n_tasks: int, n_seeds: int) -> Dict[str, object]:
    c = None if chunk in (None, "", "None", NONE, "null") else int(chunk)
    n = int(n_sample)
    return {
        "n_sample": n,
        "chunk": c,
        "batch": min(n, c) if c else n,
        "tasks": int(n_tasks),
        "seeds": int(n_seeds),
        "expected_designs": int(n_tasks) * int(n_seeds) * n,
    }


def qualname(cls) -> str:
    return f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__qualname__', getattr(cls, '__name__', '?'))}"


def kind_of_class(name: str) -> str:
    return "fused" if name == FUSED_CLASS else "plain"


def layernorm_of_model(model) -> Tuple[str, str]:
    """Return (kind, qualname) of the first leaf LayerNorm module in the built model."""
    first_container = None
    for m in model.modules():
        if "LayerNorm" not in type(m).__name__:
            continue
        if next(iter(m.children()), None) is None:
            name = qualname(type(m))
            return kind_of_class(name), name
        first_container = first_container or qualname(type(m))
    return "plain", first_container or NONE


def layernorm_of_env(environ=None) -> Tuple[str, str, Optional[str]]:
    """Return (kind, qualname, value) of the LayerNorm that the environment selects.

    Follows Protenix's primitives.py:49-51.
    """
    environ = os.environ if environ is None else environ
    v = environ.get(LAYERNORM_ENV) or None
    cls = FUSED_CLASS if v == FAST_LAYERNORM else PLAIN_CLASS
    return kind_of_class(cls), cls, v


def _importable(name: str) -> str:
    try:
        return "yes" if importlib.util.find_spec(name) is not None else "no"
    except (ImportError, ValueError):
        return "no"


def _dist_version(name: str) -> Optional[str]:
    from importlib import metadata

    try:
        return metadata.version(name)
    except (metadata.PackageNotFoundError, ValueError):
        return None


def kernels_facts(*, layernorm_kind: str, ds4sci: bool, source: str, environ=None) -> Dict[str, object]:
    environ = os.environ if environ is None else environ
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        tv, cu = torch.__version__, getattr(torch.version, "cuda", None) or NONE
        tf32_mm, tf32_cudnn = bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32)
    else:
        tv, cu, tf32_mm, tf32_cudnn, source = _dist_version("torch") or ABSENT, NONE, NA, NA, "metadata"
    return {
        "torch": tv,
        "cuda": cu,
        "tf32_matmul": tf32_mm,
        "tf32_cudnn": tf32_cudnn,
        "alloc_conf": environ.get("PYTORCH_CUDA_ALLOC_CONF") or UNSET,
        "layernorm": layernorm_kind,
        "deepspeed": _dist_version("deepspeed") or ABSENT,
        "ds4sci_evo_attention": "on" if ds4sci else "off",
        "flash_attn": _importable("flash_attn"),
        "cuequivariance": _importable("cuequivariance_torch"),
        "xformers": _importable("xformers"),
        "compile": "off",
        "source": source,
    }


# Matches upstream's boolean option words (get_bool_value, protenix/config/extend_types.py:48-55).
TRUE_WORDS, FALSE_WORDS = ("true", "t", "yes", "y", "1"), ("false", "f", "no", "n", "0")


def truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in TRUE_WORDS
    return bool(v)


def option_value(argv, name: str):
    val = None
    keys = {f"--{name}", f"--infer_setting.{name}"} if name == "sample_diffusion_chunk_size" else {f"--{name}"}
    if name == "model_name":  # Upstream accepts abbreviations.
        keys |= {"--model_", "--model_n", "--model_na", "--model_nam"}
    for i, a in enumerate(argv or ()):
        if a in keys and i + 1 < len(argv):
            val = argv[i + 1]
        elif any(a.startswith(k + "=") for k in keys):
            val = a.split("=", 1)[1]
    return val
