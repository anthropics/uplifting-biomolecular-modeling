"""Activate a mode: check versions, pins and the GPU, then apply the kits' optimizations.

A wrapper on `ESMC.from_pretrained` patches models as they are loaded. Activation is rejected once
an `ESMC` client exists.
"""

from __future__ import annotations

import functools
from esmc_opt._oom import is_oom
import importlib
import importlib.metadata as md
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import weakref
from typing import Dict, List, Optional, Tuple

from . import ActivationError, modes, registry
from . import report as _report

__version__ = "0.4.0"
ENV_MODE = "ESMC_OPT"
PACKAGE_ENV = (ENV_MODE,)
PACKAGE_SWITCH_ENV = (ENV_MODE,)  # Variables that set the mode of a child process that inherits them.
PINS_RELPATH = os.path.join("stock", "PINS.json")
CHECK_PINS_RELPATH = os.path.join("stock", "check_pins.py")
UPSTREAM_DISTS = ("esm", "torch", "flash_attn", "transformer_engine", "triton")
CLIENT_MODULE = "esm.models.esmc.compatibility"
CLIENT_CLASS = "ESMC"
LOG = _report.PREFIX

_STATE: Dict[str, object] = {"report": None, "hook": None, "pipe": None, "model_index": 0}
_INSTANCES: Dict[str, object] = {"state": None}


class PartialActivation(ActivationError):
    """Raised under `enable(strict=True)` if an optimization in the mode could not be applied.

    `partial` lists the optimizations not applied.
    """

    def __init__(self, partial, detail: str):
        super().__init__(f"Could not apply every optimization ({detail})")
        self.partial = list(partial)
        self.detail = detail


def tree_home() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def kits_root() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "kits")


def kit_dir(name: str) -> str:
    return os.path.join(kits_root(), registry.LEVERS[name]["dir"])


def kits_gate(levers) -> Tuple[bool, Optional[str]]:
    root = kits_root()
    if not os.path.isdir(root):
        return False, f"{root} is missing. Reinstall esmc_opt"
    for n in levers:
        d = kit_dir(n)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "__init__.py")):
            return False, f"the {n} optimization is missing from {d}. Reinstall esmc_opt"
    return True, None


def pins() -> dict:
    return json.load(open(os.path.join(tree_home(), PINS_RELPATH)))


def dist_version(name: str) -> Optional[str]:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def upstream_versions() -> Dict[str, Optional[str]]:
    return {n: dist_version(n) for n in UPSTREAM_DISTS}


# Pinned libraries whose version mismatch is reported as drift.
DRIFT_DISTS = ("torch", "triton", "flash_attn", "transformer_engine")


def version_gate(p: dict, levers) -> Tuple[bool, Dict[str, Optional[str]], Optional[str], Dict[str, str]]:
    """Check installed library versions against the pinned versions.

    Only a missing esm is rejected. Mismatches in `DRIFT_DISTS` are returned as drift.

    Returns (ok, have, reason, drift).
    """
    have = upstream_versions()
    if have["esm"] is None:
        return False, have, "the esm package is not installed. Install it at the commit listed in stock/PINS.json", {}
    want = {n: (p.get("pins") or {}).get(n) for n in DRIFT_DISTS}
    drift = {
        n: f"{have.get(n) or 'absent'}(pin_{want[n]})" for n in DRIFT_DISTS if want.get(n) and have.get(n) != want[n]
    }
    return True, have, None, drift


def _check_pins_module():
    import importlib.util

    path = os.path.join(tree_home(), CHECK_PINS_RELPATH)
    spec = importlib.util.spec_from_file_location("esmc_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def pins_gate(p: dict) -> Tuple[bool, Dict[str, dict], Optional[str]]:
    """Check that esm and transformers are at their pinned commits."""
    try:
        cp = _check_pins_module()
        bad, detail = cp.check(p.get("upstream") or {})
    except Exception as e:  # noqa: BLE001
        return False, {}, f"the dependency check could not run ({CHECK_PINS_RELPATH}: {e!r})"
    if bad:
        return False, detail, "a dependency is not at the required commit: " + "; ".join(bad)
    return True, detail, None


def nvidia_smi_probe() -> dict:
    """Return name, compute capability and memory of GPU 0 via nvidia-smi or a torch subprocess."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if out.returncode:  # Query CUDA in a subprocess so this process can still fork.
            ask = (
                "import torch; p = torch.cuda.get_device_properties(0); "
                "print(f'{p.name},{p.major}.{p.minor},{p.total_memory >> 20}')"
            )
            if not (
                cuda := subprocess.run([sys.executable, "-P", "-c", ask], capture_output=True, text=True, timeout=300)
            ).returncode:
                out = cuda
    except Exception as e:  # noqa: BLE001
        return {
            "name": None,
            "cc": None,
            "sm": None,
            "mem_mib": None,
            "probe": f"nvidia-smi unavailable ({type(e).__name__})",
        }
    if out.returncode != 0 or not out.stdout.strip():
        return {
            "name": None,
            "cc": None,
            "sm": None,
            "mem_mib": None,
            "probe": f"nvidia-smi exited with code {out.returncode}",
        }
    parts = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    name, cc = parts[0], parts[1]
    mem = None
    if len(parts) > 2:
        try:
            mem = int(parts[2].split()[0])
        except ValueError:
            mem = None
    return {"name": name, "cc": cc, "sm": "sm" + cc.replace(".", ""), "mem_mib": mem, "probe": "nvidia-smi"}


def gpu_info() -> dict:
    return nvidia_smi_probe()


def snapshot_dir(variant: str) -> Optional[str]:
    """Return the variant's Hugging Face snapshot directory, or None."""
    roots = [os.environ.get("HF_HOME"), os.path.join(os.path.expanduser("~"), ".cache", "huggingface")]
    repo = modes.VARIANT_HF_REPO[variant].replace("/", "--")
    for hf_home in [r for r in roots if r]:
        base = os.path.join(hf_home, "hub", f"models--{repo}")
        ref = os.path.join(base, "refs", "main")
        if os.path.isfile(ref):
            d = os.path.join(base, "snapshots", open(ref).read().strip())
            if os.path.isdir(d):
                return d
        snaps = os.path.join(base, "snapshots")
        if os.path.isdir(snaps):
            dirs = sorted(os.listdir(snaps))
            if dirs:
                return os.path.join(snaps, dirs[0])
    return None


def weights_dir(variant: Optional[str]) -> Optional[str]:
    return snapshot_dir(variant) if variant else None


def stack_key(rep: Optional[dict] = None) -> str:
    """Return a JIT cache key for torch, CUDA and GPU, e.g. torch2.11.0-cu130-sm90."""
    import importlib.metadata as _md

    v = _md.version("torch").split("+")[0]
    try:
        import torch

        cu = torch.version.cuda
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Could not read PyTorch's CUDA version ({type(e).__name__}: {e})") from e
    if not cu:
        raise RuntimeError("This build of PyTorch does not support CUDA")
    cu = cu.replace(".", "")
    g = (rep or {}).get("gpu") or nvidia_smi_probe()
    sm = (g or {}).get("sm")
    if not sm:
        raise RuntimeError(f"Could not read the GPU's compute capability ({(g or {}).get('probe', 'no details')})")
    return f"torch{v}-cu{cu}-{sm}"


def _client_class() -> Optional[type]:
    mod = sys.modules.get(CLIENT_MODULE)
    cls = getattr(mod, CLIENT_CLASS, None) if mod is not None else None
    return cls if isinstance(cls, type) else None


def _count_instances_of(cls: type, seed_from_gc: bool = False) -> bool:
    """Wrap `cls.__new__` to count instances created from now on."""
    st = _INSTANCES["state"]
    if st is not None and st["cls"] is cls:
        return st["wrapped"]
    live = weakref.WeakSet()
    state = {"cls": cls, "wrapped": False, "live": live, "built": 0, "weakref": True, "gc_seeded": None}
    _INSTANCES["state"] = state
    orig_new = cls.__new__

    @functools.wraps(orig_new)
    def __new__(klass, *args, **kwargs):
        obj = orig_new(klass) if orig_new is object.__new__ else orig_new(klass, *args, **kwargs)
        state["built"] += 1
        try:
            live.add(obj)
        except TypeError:
            state["weakref"] = False
        return obj

    if "__new__" not in cls.__dict__:
        try:
            __new__.__signature__ = inspect.signature(cls.__init__)
        except (TypeError, ValueError):
            pass
    try:
        cls.__new__ = staticmethod(__new__)
    except (TypeError, AttributeError):
        state["live"] = None
        return False
    if seed_from_gc:
        import gc

        n = 0
        for o in gc.get_objects():
            if cls in type(o).__mro__:  # Avoid isinstance, which raises on a dead weakref.proxy.
                n += 1
                try:
                    live.add(o)
                except TypeError:
                    state["weakref"] = False
        state["gc_seeded"] = n
    state["wrapped"] = True
    return True


def instance_check() -> dict:
    st = _INSTANCES["state"]
    cls = _client_class()
    if st is not None and st["wrapped"] and st["cls"] is cls:
        n = len(st["live"]) if (st["live"] is not None and st["weakref"]) else st["built"]
        return {"n": n, "source": "counter", "built": st["built"]}
    if cls is None:
        return {"n": 0, "source": "none"}
    import gc

    return {"n": sum(1 for o in gc.get_objects() if cls in type(o).__mro__), "source": "gc"}


def kit_levers_applied() -> List[str]:
    """List optimizations that imported kits report as already applied."""
    out = []
    for name in registry.LEVER_ORDER:
        mod = sys.modules.get(registry.lever_module(name))
        if mod is None:
            continue
        st = getattr(mod, "_state", None)
        if isinstance(st, dict) and st.get("applied"):
            out.append(name)
        fn = getattr(mod, "is_applied", None)
        if callable(fn) and name not in out:
            try:
                if fn():
                    out.append(name)
            except Exception:  # noqa: BLE001
                pass
    return out


class _OnImport:
    """Meta-path finder that calls `callback(module)` once `modname` has executed."""

    def __init__(self, modname: str, callback):
        self.modname, self.callback = modname, callback

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.modname:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:  # noqa: BLE001
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            try:
                sys.meta_path.remove(self)
            except ValueError:
                pass
            self.callback(module)

        spec.loader.exec_module = exec_module
        return spec


def _on_import(modname: str, callback) -> None:
    mod = sys.modules.get(modname)
    if mod is not None:
        callback(mod)
        return
    sys.meta_path.insert(0, _OnImport(modname, callback))


def _kit(name: str):
    return importlib.import_module(registry.lever_module(name))


def _apply_pipe(rep: dict) -> dict:
    """Apply the `pipe` kit, which speeds up loading and tokenization."""
    kit = _kit("pipe")
    wd = weights_dir(rep["variant"])
    rec = {"lever": "pipe", "kit": registry.LEVERS["pipe"]["dir"], "weights_dir": wd}
    try:
        r = kit.apply("sdk", "auto", weights_dir=wd)
        rec.update({"applied": True, "levers": list(r.get("levers") or []), "record": r})
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        rec.update({"applied": False, "refused": f"{type(e).__name__}: {str(e)[:300]}"})
    return rec


def _apply_model_lever(name: str, client, rep: dict) -> dict:
    """Apply one kit to a loaded client and record the result or error."""
    kit = _kit(name)
    model = getattr(client, "model", client)
    rec = {"lever": name, "kit": registry.LEVERS[name]["dir"]}
    t0 = time.perf_counter()
    try:
        r = kit.apply(model)
        rec.update({"applied": True, "record": _jsonable(r), "t_s": round(time.perf_counter() - t0, 4)})
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        rec.update(
            {
                "applied": False,
                "refused": f"{type(e).__name__}: {str(e)[:400]}",
                "t_s": round(time.perf_counter() - t0, 4),
            }
        )
    return rec


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        return json.loads(json.dumps(x, default=str))


def apply_to(client, trigger: str = "explicit", model_name=None) -> dict:
    """Apply the active mode's optimizations to a loaded client."""
    rep = _STATE["report"]
    if not rep or not rep.get("active"):
        raise ActivationError("No mode is active. Call esmc_opt.enable() before apply_to().")
    _STATE["model_index"] += 1
    variant = rep.get("variant")
    named = _variant_of_model_name(model_name) if model_name is not None else None
    if named is not None and named != variant:
        res = modes.resolve(rep["mode"], named, rep.get("regime") or modes.DEFAULT_REGIME)
        if tuple(res["levers"]) != tuple(rep.get("levers") or ()):
            raise ActivationError(
                f"model#{_STATE['model_index']} ({model_name}: variant {named}) needs the optimizations "
                f"{','.join(res['levers'])}, but this process uses {','.join(rep.get('levers') or ())} (variant "
                f"{variant}). Load it in a separate process."
            )
        variant = named
    rec = {
        "model_index": _STATE["model_index"],
        "variant": variant,
        "trigger": trigger,
        "levers_applied": [],
        "levers_fallback": [],
        "kits": {},
    }
    t0 = time.perf_counter()
    pipe = _STATE.get("pipe")
    if pipe is not None:
        (rec["levers_applied"] if pipe.get("applied") else rec["levers_fallback"]).append("pipe")
        rec["kits"]["pipe"] = pipe
    for name in rep["levers"]:
        if name == "pipe":
            continue
        r = _apply_model_lever(name, client, rep)
        rec["kits"][name] = r
        (rec["levers_applied"] if r["applied"] else rec["levers_fallback"]).append(name)
    rec["t_apply_s"] = round(time.perf_counter() - t0, 4)
    rec["partial"] = partial_levers(rec)
    rep.setdefault("models", []).append({k: v for k, v in rec.items() if k != "kits"})
    rep["levers_applied"] = rec["levers_applied"]
    rep["levers_fallback"] = rec["levers_fallback"]
    rep["partial"] = rec["partial"]
    rep["kit_records"] = rec["kits"]
    print(_report.applied_line(rep, rec) if _report.verbose() else _report.short_applied_line(rec), flush=True)
    if rec["levers_fallback"] and not _STATE.get("strict"):
        from .kits.stock_faults import warn

        if "fused" in rec["levers_fallback"]:
            _kit("fused").undo(getattr(client, "model", client))
        for name in rec["levers_fallback"]:
            lost = "forward pass" if name == "fused" else "loader and tokenizer"
            warn(f"using the slower original {lost}. Cause: {rec['kits'][name]['refused']}")
        return rec
    if rec["levers_fallback"]:
        refuse_partial(rec["levers_fallback"], rec["kits"])
    return rec


def refuse_partial(partial, kit_records=None):
    detail = _report.partial_detail(partial, kit_records)
    print(_report.partial_refused_line(detail), flush=True)
    raise PartialActivation(partial, detail)


def partial_levers(rec: dict) -> List[str]:
    """Return the optimizations not fully applied to one client."""
    kits = rec.get("kits") or {}
    out = list(rec.get("levers_fallback") or [])
    out += [x for x in (rec.get("levers_applied") or []) if (kits.get(x.split("[", 1)[0]) or {}).get("fallback")]
    return out


def _warn_not_served() -> None:
    from .kits.stock_faults import warn

    warn(
        "this model is not optimized. Only esm's own classes for ESM C 300M, 600M and 6B, loaded onto a GPU in "
        "bfloat16, are supported."
    )


def _serve(model) -> None:
    import torch

    encoder, rep = getattr(model, "esmc", model), _STATE["report"]
    plain = (
        type(model).__module__.startswith("esm.")
        and type(encoder).forward is sys.modules["esm.models.esmc.model"].EsmcModel.forward
    )
    size = plain and _kit("fused").model_gate(encoder)["size"]
    if not size or not all(
        p.is_cuda and p.get_device() == torch.cuda.current_device() and p.dtype == torch.bfloat16
        for p in encoder.parameters()
    ):
        return _warn_not_served()
    headless = torch.nn.ModuleDict({"esmc": encoder})  # Wrap the encoder so that the warm-up call runs no head.
    headless.config, headless.forward = encoder.config, lambda **inputs: encoder(**inputs)
    if rep.get("variant") is None:
        _resolve_variant_from_model_name(rep, modes.VARIANT_MODEL_NAME[size])
    apply_to(headless, trigger="from_pretrained", model_name=modes.VARIANT_MODEL_NAME[size])


def _install_hook() -> None:
    """Wrap `ESMC.from_pretrained` to apply the active mode to loaded clients.

    Nested calls, such as from the `pipe` kit's loader, run the original method.
    """

    def _patch(mod):
        cls = getattr(mod, CLIENT_CLASS, None)
        if not isinstance(cls, type) or getattr(cls, "_esmc_opt_wrapped", False):
            return
        orig = cls.__dict__["from_pretrained"]
        orig_fn = orig.__func__
        guard = {"depth": 0, "lock": threading.RLock()}

        @functools.wraps(orig_fn)
        def from_pretrained(*args, **kwargs):
            with guard["lock"]:  # Serialize loads, since they modify process-wide state.
                return load(*args, **kwargs)

        def load(klass, *args, **kwargs):
            rep = _STATE["report"]
            if guard["depth"] > 0 or not rep or not rep.get("active"):
                return orig_fn(klass, *args, **kwargs)
            guard["depth"] += 1
            t0 = time.perf_counter()
            # Same default as upstream's `from_pretrained`.
            name = args[0] if args else kwargs.get("model_name", mod.ESMC_600M)
            try:
                if getattr(orig_fn, "__globals__", None) is not vars(mod):
                    # Another wrapper on `from_pretrained` may change the model before we record it.
                    from .kits.stock_faults import warn

                    cause = "ESMC.from_pretrained was replaced before esmc_opt.enable()"
                    if _STATE.get("strict"):
                        raise ActivationError(cause)
                    warn(f"using the slower original loader and forward pass. Cause: {cause}")
                    return orig_fn(klass, *args, **kwargs)
                pipe = _STATE.get("pipe")
                if pipe and pipe.get("applied") and _kit("pipe").serves_load(pipe.get("levers") or ()):
                    kwargs.pop("model_name", None)
                    kw = dict(kwargs)
                    if len(args) > 1:
                        kw["device"] = args[1]
                    if len(args) > 2:
                        kw["use_flash_attn"] = args[2]
                    import torch

                    dev = kw.pop("device", None)
                    dev = (
                        torch.device(dev)
                        if dev is not None
                        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    )
                    client = _kit("pipe").from_pretrained_sdk(
                        name, device=dev, load=functools.partial(orig_fn, cls), **kw
                    )
                else:
                    client = orig_fn(cls, *args, **kwargs)
            finally:
                guard["depth"] -= 1
            rep["t_load_s"] = round(time.perf_counter() - t0, 4)
            # Identify the model by its size, since the name may be a repo id or a directory.
            size = _kit("fused").model_gate(client.model)["size"]
            if size is None or client.device.type != "cuda":
                _warn_not_served()
                return client if klass is cls else klass(model=client.model)
            name = modes.VARIANT_MODEL_NAME[size]
            if rep.get("variant") is None:
                _resolve_variant_from_model_name(rep, name)
            from . import kernels as _kernels  # Report which kernels the unpatched model uses.

            call = dict(kwargs)
            if len(args) > 1:  # Handle positional device and use_flash_attn as in compatibility.py:154-158.
                call.update(dict(zip(("device", "use_flash_attn"), args[1:3])))
            rep["kernels"] = {
                k: v
                for k, v in _kernels.prove_once(
                    client,
                    mode=rep["mode"],
                    via="kit",
                    regime=rep.get("regime"),
                    call=call,
                    rule=modes.call_rule(rep["mode"], rep.get("regime")),
                ).items()
                if k in ("words", "expected", "stack_token", "verdict", "line", "regime")
            }
            apply_to(client, trigger="from_pretrained", model_name=name)
            return client if klass is cls else klass(model=client.model)

        base = getattr(sys.modules.get("esm.models.esmc.model"), "EsmcPreTrainedModel", None)
        if base is not None:
            stock_load = base.from_pretrained.__func__

            @functools.wraps(stock_load)
            def load_model(*args, **kwargs):
                with guard["lock"]:
                    model = stock_load(*args, **kwargs)
                    if not guard["depth"]:
                        _serve(model)
                    return model

            base.from_pretrained = classmethod(load_model)
        cls.from_pretrained = classmethod(from_pretrained)
        cls._esmc_opt_wrapped = True
        _count_instances_of(cls, seed_from_gc=True)
        _STATE["hook"] = f"{CLIENT_MODULE}.{CLIENT_CLASS}.from_pretrained"

    _on_import(CLIENT_MODULE, _patch)
    watch_stock_faults()


@functools.cache
def watch_stock_faults() -> None:
    from .kits import stock_faults

    for name in stock_faults.MODULES:
        _on_import(name, stock_faults.watch)


def _variant_of_model_name(model_name):
    try:
        return modes.check_variant(model_name)
    except Exception:  # noqa: BLE001
        return None


def _resolve_variant_from_model_name(rep: dict, model_name) -> None:
    v = next((k for k, n in modes.VARIANT_MODEL_NAME.items() if n == model_name), None)
    if v is None:
        raise ActivationError(
            f"Unsupported model {model_name!r} (supported: "
            f"{', '.join(f'{k}={n}' for k, n in modes.VARIANT_MODEL_NAME.items())})"
        )
    res = modes.resolve(rep["mode"], v, rep.get("regime") or modes.DEFAULT_REGIME)
    rep.update({"variant": v, "levers": res["levers"], "levers_out": res["levers_out"]})


def off_was_asked() -> bool:
    return "off" in (os.environ.get(ENV_MODE, "").strip().lower(), status().get("mode"))


def status() -> dict:
    rep = _STATE["report"]
    return dict(rep) if rep else {"active": False, "reason": "esmc_opt.enable() has not been called"}


def _base_report(mode, variant, regime, trigger) -> dict:
    return {
        "active": False,
        "mode": mode,
        "variant": variant,
        "regime": regime,
        "trigger": trigger,
        "package_version": __version__,
        "levers": (),
        "levers_out": {},
        "levers_applied": [],
        "levers_fallback": [],
        "partial": [],
        "upstream": upstream_versions(),
        "gpu": None,
        "kits_root": kits_root(),
        "tree_home": tree_home(),
    }


def kit_env_present():
    """Return the kits' own environment variables that are set."""
    # Ignore values set by the kits themselves, which worker processes inherit.
    return sorted(
        k for k in registry.KIT_ENV_NAMES if k in os.environ and os.environ[k] not in ("pipe", "boot", "fused")
    )


def activate(
    mode: str,
    variant: Optional[str] = None,
    regime: Optional[str] = None,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """Activate a mode and return its report.

    With `strict`, raise ActivationError if activation is rejected.
    """
    variant = (variant or "").strip().lower() or None
    if (
        variant is not None
        and variant not in modes.VARIANTS
        and variant in set(modes.VARIANT_MODEL_NAME[k] for k in modes.VARIANTS)
    ):
        variant = modes.check_variant(variant)
    regime = (regime or "").strip().lower() or modes.DEFAULT_REGIME
    try:
        m = modes.check_mode(mode)
    except modes.ResolveError as e:
        return _refuse(_base_report(mode, variant, regime, trigger), str(e), strict)
    prev = _STATE["report"]
    if prev is not None and not dry_run:
        same = (prev.get("mode"), prev.get("variant"), prev.get("regime")) == (
            m,
            variant or prev.get("variant"),
            regime,
        )
        if same:
            return dict(prev)
        return _refuse(
            _base_report(m, variant, regime, trigger),
            f"already enabled with mode={prev.get('mode')} variant={prev.get('variant')} regime={prev.get('regime')}. "
            "Start a new process to change these settings",
            strict,
        )
    rep = _base_report(m, variant, regime, trigger)
    rep["dry_run"] = bool(dry_run)
    env_mode = (os.environ.get(ENV_MODE) or "").strip().lower()
    if env_mode and env_mode != m:
        return _refuse(
            rep, f"{ENV_MODE}={env_mode!r} disagrees with the requested mode {m!r}. Set only one of them", strict
        )
    if m in modes.STOCK_MODES:
        rep.update({"reason": f"mode {m}: {modes.describe(m)}"})
        if not dry_run:
            _STATE["report"] = rep
        rep.pop("dry_run", None)
        _report.log_activation(rep)
        return dict(rep)
    present = kit_env_present()
    if present:
        return _refuse(rep, f"the environment variable {','.join(present)} is reserved for esmc_opt. Unset it", strict)
    try:
        if variant is not None:
            res = modes.resolve(m, variant, regime)
        else:
            res = {
                "mode": m,
                "variant": None,
                "regime": modes.check_regime(regime),
                "levers": tuple(modes.KIT_MODES[m]),
                "levers_out": {},
            }
            rep["variant_from"] = "the model loaded by ESMC.from_pretrained"
    except modes.ResolveError as e:
        return _refuse(rep, str(e), strict)
    rep.update(
        {"variant": res["variant"], "regime": res["regime"], "levers": res["levers"], "levers_out": res["levers_out"]}
    )
    ok, why = kits_gate(res["levers"])
    if not ok:
        return _refuse(rep, why, strict)
    try:
        p = pins()
    except Exception as e:  # noqa: BLE001
        return _refuse(rep, f"could not read stock/PINS.json: {e!r}", strict)
    ok, have, why, drift = version_gate(p, res["levers"])
    rep["upstream"] = have
    rep["drift"] = drift
    if not ok:
        return _refuse(rep, why, strict)
    ok, detail, why = pins_gate(p)
    rep["pins"] = detail
    if not ok:
        return _refuse(rep, why, strict)
    gpu = gpu_info()
    rep["gpu"] = gpu
    if not gpu.get("name"):
        return _refuse(rep, f"no visible GPU ({gpu.get('probe')}). The optimizations need an NVIDIA GPU", strict)
    applied = kit_levers_applied()
    if applied:
        return _refuse(
            rep,
            f"optimizations were already applied in this process ({', '.join(applied)}). Call esmc_opt.enable() first",
            strict,
        )
    ic = instance_check()
    rep["instances_at_activation"] = ic
    if ic["n"] > 0:
        return _refuse(
            rep,
            f"{ic['n']} {CLIENT_CLASS} model(s) already exist in this process and would not be optimized. Call "
            "esmc_opt.enable() before loading a model",
            strict,
        )
    if dry_run:
        _report.log_activation(rep)
        return dict(rep)
    from . import kernels as _kernels

    _kernels.listen()  # Start listening before upstream is imported, to capture its kernel warnings.
    if "pipe" in res["levers"]:
        _STATE["pipe"] = _apply_pipe(rep)
        rep["pipe"] = {k: v for k, v in _STATE["pipe"].items() if k != "record"}
    rep["active"] = True
    _STATE["report"] = rep
    _install_hook()
    _report.register_exit_tally()
    _report.log_activation(rep)
    return dict(rep)


def _refuse(rep: dict, reason: str, strict: bool) -> dict:
    rep["active"] = False
    rep["reason"] = reason
    _report.log_activation(rep)
    if strict:
        raise ActivationError(reason)
    return dict(rep)
