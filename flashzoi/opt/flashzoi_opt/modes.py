"""Flashzoi modes and how each resolves to the kit's optimizations.

The kit's tables are parsed from its source files to avoid importing torch.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

ENV_MODE = "FLASHZOI_OPT"
MODES = ("off", "exact")
DEFAULT_MODE = "exact"
KIT_MODES = ("exact",)
# Keyword arguments to `KitRunner` for each mode. `exact` uses the kit's defaults.
MODE_ARGS = {"off": None, "exact": {}}
KIT_RELPATH = os.path.join("opt", "forward", "flashzoi_kit")
KIT_MODULE = "flashzoi_engines.flashzoi.kits.v1_25"
KIT_INIT_RELPATH = os.path.join("flashzoi_engines", "flashzoi", "kits", "v1_25", "__init__.py")
KIT_WRAP_RELPATH = os.path.join("flashzoi_engines", "flashzoi", "kits", "v1_25", "_wrap.py")
KIT_TABLE_NAMES = ("LEVERS", "LEVER_CLASS", "PINS", "ARM")
KIT_KNOBS = ("numerics",)


@dataclass
class Resolution:
    mode: str
    components: Tuple[str, ...] = ()
    knobs: Dict[str, str] = field(default_factory=dict)
    constructor_kwargs: Dict[str, str] = field(default_factory=dict)
    kit_arm: Optional[str] = None
    notes: list = field(default_factory=list)

    @property
    def apply_line(self) -> str:
        args = "".join(f", {k}={v!r}" for k, v in self.constructor_kwargs.items())
        return f"kit.KitRunner(model{args})" if self.mode != "off" else "none"

    @property
    def component_line(self) -> str:
        return ",".join(self.components) if self.components else "none"

    @property
    def knob_line(self) -> str:
        return ",".join(f"{k}={v}" for k, v in self.knobs.items()) if self.knobs else "none"


def _literal_assignments(path: str, names) -> dict:
    tree = ast.parse(open(path, "rb").read(), filename=path)
    out: dict = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        t = node.targets[0]
        try:
            if isinstance(t, ast.Name) and t.id in names:
                out[t.id] = ast.literal_eval(node.value)
            elif (
                isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Name)
                and t.value.id in names
                and t.value.id in out
            ):
                out[t.value.id] = dict(out[t.value.id])
                out[t.value.id][ast.literal_eval(t.slice)] = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue
    return out


def kit_init_path(kit_root: str) -> str:
    return os.path.join(kit_root, KIT_INIT_RELPATH)


def kit_class_rules(kit_root: str):
    import importlib.util

    rules = os.path.join(os.path.dirname(kit_init_path(kit_root)), "_class_records.py")
    if not os.path.isfile(rules):
        return None
    spec = importlib.util.spec_from_file_location("_fz_kit_class_records", rules)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kit_class_record(kit_root: str, device_name: str, cc=None, memory_mib=None):
    """Summarize the first `class_records/` entry that matches the device, or return None."""
    import glob, json

    kdir = os.path.dirname(kit_init_path(kit_root))
    mod = kit_class_rules(kit_root)
    if mod is None:
        return None
    for path in sorted(glob.glob(os.path.join(kdir, "class_records", "*.json"))):
        if not os.path.isfile(path):
            continue
        try:
            rec = json.load(open(path))
        except (OSError, ValueError):
            continue
        if mod.record_serves(rec, device_name, cc, memory_mib):
            return {"path": path, **{k: rec.get(k) for k in ("class", "sm", "memory_mib")}}
    return None


def kit_table(kit_root: str) -> dict:
    """Read the kit's tables and `KitRunner` knob defaults from its source files."""
    init = kit_init_path(kit_root)
    if not os.path.isfile(init):
        raise FileNotFoundError(f"{init} was not found. The installation must include {KIT_INIT_RELPATH}")
    t = _literal_assignments(init, KIT_TABLE_NAMES)
    missing = [n for n in ("LEVERS", "LEVER_CLASS", "PINS", "ARM") if n not in t]
    if missing:
        raise KeyError(f"the constants {missing} are missing from {init}")
    t["LEVERS"] = tuple(t["LEVERS"])
    t["knob_defaults"], t["knob_choices"] = knob_signature(os.path.join(kit_root, KIT_WRAP_RELPATH))
    t["kit_root"] = kit_root
    return t


def knob_signature(wrap_path: str) -> tuple:
    """Return (defaults, choices) for the `KitRunner.__init__` knobs, parsed from `_wrap.py`."""
    tree = ast.parse(open(wrap_path, "rb").read(), filename=wrap_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            args = node.args
            names = [a.arg for a in args.args]
            if not all(k in names for k in KIT_KNOBS):
                continue
            defaults = dict(zip(names[len(names) - len(args.defaults) :], args.defaults))
            out, choices = {}, {}
            for k in KIT_KNOBS:
                if k not in defaults:
                    raise KeyError(f"{wrap_path}: KitRunner.__init__ has no default for {k}")
                out[k] = ast.literal_eval(defaults[k])
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Compare)
                    and isinstance(sub.left, ast.Name)
                    and sub.left.id in KIT_KNOBS
                    and len(sub.ops) == 1
                    and isinstance(sub.ops[0], ast.NotIn)
                    and isinstance(sub.comparators[0], ast.Tuple)
                ):
                    choices[sub.left.id] = tuple(ast.literal_eval(sub.comparators[0]))
            for k in KIT_KNOBS:
                if k not in choices:
                    raise KeyError(f"{wrap_path}: could not read the accepted values of {k} from KitRunner.__init__")
            return out, choices
    raise KeyError(f"{wrap_path}: found no KitRunner.__init__ with the arguments {KIT_KNOBS}")


def knob_defaults(wrap_path: str) -> Dict[str, str]:
    return knob_signature(wrap_path)[0]


def check_mode(mode: Optional[str]) -> str:
    """Return the mode from the argument, $FLASHZOI_OPT or DEFAULT_MODE."""
    m = (mode if mode is not None else os.environ.get(ENV_MODE, "")).strip().lower() or DEFAULT_MODE
    if m not in MODES:
        raise ValueError(f"unknown mode {m!r}; expected one of {MODES}")
    return m


def resolve(mode: str, kit_root: str) -> Resolution:
    """Resolve a mode to the kit's optimizations and `KitRunner` arguments."""
    mode = check_mode(mode)
    if mode == "off":
        return Resolution(mode="off", notes=["runs the original code, without optimizations"])
    t = kit_table(kit_root)
    args = dict(MODE_ARGS[mode])
    for k, v in args.items():
        if v not in t["knob_choices"][k]:
            raise ValueError(f"mode {mode}: {k}={v!r} must be one of {t['knob_choices'][k]}")
    knobs = dict(t["knob_defaults"])
    knobs.update(args)
    return Resolution(
        mode=mode, components=tuple(t["LEVERS"]), knobs=knobs, constructor_kwargs=args, kit_arm=t.get("ARM")
    )


def stack_key(cc: Optional[str], triton_version: Optional[str]) -> str:
    """Return `<compute capability>|<Triton major.minor>`, such as `9.0|3.1`."""
    cc_part = cc if cc else "unknown:no_cc"
    if triton_version:
        tv = ".".join(str(triton_version).split("+")[0].split(".")[:2])
    else:
        tv = "unknown:no_triton"
    return f"{cc_part}|{tv}"


def jit_cache_key(version: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None) -> str:
    """Return the JIT cache key, such as `torch2.5.1-cu124-sm90`.

    Raises RuntimeError if a part can't be read, rather than producing a wrong key.
    """
    if version is None:
        try:
            import importlib.metadata as _md

            version = _md.version("torch")
        except Exception:  # noqa: BLE001
            version = None
        if version is None:
            try:
                import torch as _t

                version = getattr(_t, "__version__", None)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"could not import torch to read its version: {e!r}") from e
        if version is None:
            raise RuntimeError("could not find torch's version")
    base, _, local = version.partition("+")
    if cuda is None:
        if local.startswith("cu") and local[2:].isdigit():
            cuda = local[2:]
        else:
            try:
                import torch as _t

                cuda = getattr(getattr(_t, "version", None), "cuda", None)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"could not import torch to read its CUDA version: {e!r}") from e
            if cuda is None:
                raise RuntimeError("this build of torch does not support CUDA. Install one that does.")
            cuda = cuda.replace(".", "")
    if cc is None:
        try:
            import torch as _t

            available = _t.cuda.is_available()
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"could not use torch to detect the GPU: {e!r}") from e
        if not available:
            raise RuntimeError("torch cannot find a CUDA GPU")
        maj, mnr = _t.cuda.get_device_capability(0)
        cc = f"{maj}{mnr}"
    cuda = str(cuda).replace(".", "")
    cc = str(cc).replace(".", "")
    return f"torch{base}-cu{cuda}-sm{cc}"
