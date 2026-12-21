"""JAX compilation cache and XLA autotune results, keyed by library versions and GPU.

The settings must be applied before jax initializes its backends. One process dumps the autotune
results and the others load them, so that all run the same executables.

This module never imports jax.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from typing import Mapping, MutableMapping, Optional

from .. import gates

CACHE_DIR_VAR = "JAX_COMPILATION_CACHE_DIR"
STORE_ALL = {"JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0", "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0"}
JAX_CONFIG = {
    "jax_compilation_cache_dir": None,
    "jax_persistent_cache_min_compile_time_secs": 0.0,
    "jax_persistent_cache_min_entry_size_bytes": 0,
}
XLA_FLAGS_VAR = "XLA_FLAGS"
AUTOTUNE_FILENAME = "xla_autotune_results.pb"
FLAG_LOAD = "--xla_gpu_load_autotune_results_from"
FLAG_DUMP = "--xla_gpu_dump_autotune_results_to"
AUTOTUNE_MODES = ("auto", "load", "dump", "off")
PLUGIN_DIST = "jax-cuda12-plugin"


class PccError(RuntimeError):
    """Raised when the cache key, autotune mode or process state prevents enabling the cache."""


def gpu_slug(name: str) -> str:
    """Return a GPU name as a lowercase slug, e.g. `nvidia-h100-80gb-hbm3`."""
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")


def plugin_label(plugin_dist: str) -> str:
    parts = [p for p in re.split(r"[^a-z0-9]+", str(plugin_dist).lower()) if p and p != "jax"]
    return "".join(parts) or "plugin"


def _base(v) -> str:
    return str(v).partition("+")[0]


def _live_version(module_name: str) -> Optional[str]:
    m = sys.modules.get(module_name)
    v = getattr(m, "__version__", None) if m is not None else None
    if v is None and m is not None:
        v = getattr(getattr(m, "version", None), "__version__", None)
    return str(v) if v else None


_MISSING = {
    "jax": "pcc.key: no installed 'jax' distribution and no jax_version given",
    "jaxlib": "pcc.key: no installed 'jaxlib' distribution and no jaxlib_version given",
    "plugin": (
        "pcc.key: no installed '{plugin_dist}' distribution and no plugin_version given (pass plugin_dist= "
        "for another PJRT plugin)"
    ),
    "gpu": "pcc.key: no GPU name (nvidia-smi found no device) and no gpu_name given",
}


def key_facts(
    jax_version: Optional[str] = None,
    jaxlib_version: Optional[str] = None,
    plugin_version: Optional[str] = None,
    gpu_name: Optional[str] = None,
    *,
    plugin_dist: str = PLUGIN_DIST,
) -> dict:
    """Compute the cache key and its parts, substituting a per-process token for unknown parts.

    A shared placeholder for unknown parts would let different stacks silently share one cache.
    """
    from ..jit_cache import isolation_token  # noqa: PLC0415
    from ..report import word as _word  # noqa: PLC0415

    iso = "unknown" + isolation_token()
    parts = {
        "jax": jax_version or gates.dist_version("jax") or _live_version("jax"),
        "jaxlib": jaxlib_version or gates.dist_version("jaxlib") or _live_version("jaxlib"),
        "plugin": plugin_version or gates.dist_version(plugin_dist),
        "gpu": gpu_name or gates.nvidia_smi_probe(keys=("name",)).get("name"),
    }
    unknown = [n for n in ("jax", "jaxlib", "plugin", "gpu") if not parts[n]]
    jv, lv, pv = (_base(parts[n]) if parts[n] else iso for n in ("jax", "jaxlib", "plugin"))
    gn = gpu_slug(parts["gpu"]) if parts["gpu"] else iso
    return {
        "key": f"jax{jv}-jaxlib{lv}-{plugin_label(plugin_dist)}{pv}-{gn}",
        "parts": parts,
        "unknown": unknown,
        "word": _word("cache_key", "unknown", *unknown) if unknown else None,
    }


def key(
    jax_version: Optional[str] = None,
    jaxlib_version: Optional[str] = None,
    plugin_version: Optional[str] = None,
    gpu_name: Optional[str] = None,
    *,
    plugin_dist: str = PLUGIN_DIST,
    exact: bool = True,
) -> str:
    """Return the cache key for the (jax, jaxlib, PJRT plugin, GPU) stack.

    With `exact=True`, raise if any part is unknown.
    """
    if not exact:
        return key_facts(jax_version, jaxlib_version, plugin_version, gpu_name, plugin_dist=plugin_dist)["key"]
    jv = jax_version or gates.dist_version("jax")
    if not jv:
        raise gates.cannot_run(PccError(_MISSING["jax"]))
    lv = jaxlib_version or gates.dist_version("jaxlib")
    if not lv:
        raise gates.cannot_run(PccError(_MISSING["jaxlib"]))
    pv = plugin_version or gates.dist_version(plugin_dist)
    if not pv:
        raise gates.cannot_run(PccError(_MISSING["plugin"].format(plugin_dist=plugin_dist)))
    gn = gpu_name or gates.nvidia_smi_probe(keys=("name",)).get("name")
    if not gn:
        raise gates.cannot_run(PccError(_MISSING["gpu"]))
    return f"jax{_base(jv)}-jaxlib{_base(lv)}-{plugin_label(plugin_dist)}{_base(pv)}-{gpu_slug(gn)}"


def cache_dir(root: str, cache_key: str, *parts: str) -> str:
    return os.path.join(root, cache_key, *(parts or ("xla",)))


def autotune_file_of(cache_dir_: str, autotune_file: Optional[str] = None) -> str:
    return autotune_file or os.path.join(cache_dir_, AUTOTUNE_FILENAME)


def xla_flags_split(flags: Optional[str]) -> list:
    return [f for f in str(flags or "").split() if f]


def _flag_name(flag: str) -> str:
    return flag.split("=", 1)[0]


def xla_flags_append(existing: Optional[str], *flags: str) -> str:
    """Append flags to an `XLA_FLAGS` string, never replacing an existing flag."""
    out = xla_flags_split(existing)
    names = {_flag_name(f) for f in out}
    for f in flags:
        if f and _flag_name(f) not in names:
            out.append(f)
            names.add(_flag_name(f))
    return " ".join(out)


def xla_flags_autotune(flags: Optional[str]) -> Optional[dict]:
    for f in xla_flags_split(flags):
        n, _, v = f.partition("=")
        if n == FLAG_LOAD:
            return {"mode": "load", "file": v}
        if n == FLAG_DUMP:
            return {"mode": "dump", "file": v}
    return None


def autotune_mode(autotune_file: str, requested: str = "auto", *, exact: bool = True) -> str:
    """Resolve the autotune mode to `load`, `dump`, `off` or `cold`.

    If the results file to load is missing, return `cold`, or raise when `exact=True`.
    """
    if requested not in AUTOTUNE_MODES:
        raise PccError(f"pcc.autotune_mode: '{requested}' is not one of {', '.join(AUTOTUNE_MODES)}")
    if requested in ("auto", "load"):
        if os.path.isfile(autotune_file):
            return "load"
        if not exact:
            return "cold"
        raise gates.cannot_run(
            PccError(
                f"pcc: autotune results not found at {autotune_file}. Run the warm command (autotune='dump') once for "
                "these library versions and this GPU type before other runs."
            )
        )
    return requested


def autotune_flag(mode: str, autotune_file: str) -> Optional[str]:
    if mode == "load":
        return f"{FLAG_LOAD}={autotune_file}"
    if mode == "dump":
        return f"{FLAG_DUMP}={autotune_file}"
    if mode in ("off", "cold"):
        return None
    raise PccError(f"pcc.autotune_flag: '{mode}' is not load | dump | off | cold")


def plan(
    cache_dir_: str,
    *,
    autotune: str = "auto",
    autotune_file: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
    exact: bool = True,
) -> dict:
    """Return the cache settings and environment variables to set, without modifying `environ`."""
    from ..report import word as _word  # noqa: PLC0415

    environ = os.environ if environ is None else environ
    at_file = autotune_file_of(cache_dir_, autotune_file)
    mode = autotune_mode(at_file, autotune, exact=exact)
    exports = {CACHE_DIR_VAR: cache_dir_, **STORE_ALL}
    flag = autotune_flag(mode, at_file)
    existing = environ.get(XLA_FLAGS_VAR)
    if flag is not None:
        exports[XLA_FLAGS_VAR] = xla_flags_append(existing, flag)
    elif existing:
        exports[XLA_FLAGS_VAR] = existing
    words = [_word("autotune", "cold")] if mode == "cold" else []
    return {
        "cache_dir": cache_dir_,
        "autotune": mode,
        "autotune_file": at_file,
        "exact": bool(exact),
        "words": words,
        "exports": exports,
    }


def env(
    cache_dir_: str,
    *,
    autotune: str = "auto",
    autotune_file: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
    exact: bool = True,
) -> dict:
    return plan(cache_dir_, autotune=autotune, autotune_file=autotune_file, environ=environ, exact=exact)["exports"]


def in_force(environ: Optional[Mapping[str, str]] = None, jax_module=None) -> dict:
    environ = os.environ if environ is None else environ
    jax = sys.modules.get("jax") if jax_module is None else jax_module
    live = None
    if jax is not None:
        try:
            live = getattr(jax.config, "jax_compilation_cache_dir", None) or None
        except Exception:  # noqa: BLE001
            live = None
    return {
        "cache_dir_env": environ.get(CACHE_DIR_VAR) or None,
        "cache_dir_config": live,
        "pin": xla_flags_autotune(environ.get(XLA_FLAGS_VAR)),
    }


def already_enabled(environ: Optional[Mapping[str, str]] = None, jax_module=None) -> Optional[str]:
    """Describe any cache directory or autotune flag already in force, else None."""
    f = in_force(environ, jax_module)
    reasons = []
    if f["cache_dir_env"]:
        reasons.append(f"{CACHE_DIR_VAR}={f['cache_dir_env']} (environment)")
    if f["cache_dir_config"]:
        reasons.append(f"jax_compilation_cache_dir={f['cache_dir_config']} (jax.config)")
    if f["pin"]:
        reasons.append(f"{XLA_FLAGS_VAR} autotune {f['pin']['mode']}={f['pin']['file']}")
    return "; ".join(reasons) or None


def backend_initialized(jax_module=None) -> Optional[bool]:
    """Return whether jax's backends are initialized, or None if jax isn't imported or can't say."""
    jax = sys.modules.get("jax") if jax_module is None else jax_module
    if jax is None:
        return None
    try:
        xb = sys.modules.get("jax._src.xla_bridge")
        if xb is not None and hasattr(xb, "backends_are_initialized"):
            return bool(xb.backends_are_initialized())
    except Exception:  # noqa: BLE001
        pass
    return None


def backend_state(jax_module=None) -> str:
    jax = sys.modules.get("jax") if jax_module is None else jax_module
    if jax is None:
        return "no_jax"
    b = backend_initialized(jax)
    return "unknown" if b is None else ("initialized" if b else "uninitialized")


def enable(
    cache_dir_: str,
    *,
    autotune: str = "auto",
    autotune_file: Optional[str] = None,
    environ: Optional[MutableMapping[str, str]] = None,
    makedirs: bool = True,
    jax_module=None,
    exact: bool = True,
) -> dict:
    """Apply the cache settings to this process, and to `jax.config` if jax is imported.

    Do nothing if they are already in force. Otherwise raise on a conflicting setting, or if
    backends are already initialized, because `XLA_FLAGS` is read at backend initialization.
    """
    from ..report import word as _word  # noqa: PLC0415

    environ = os.environ if environ is None else environ
    jax = sys.modules.get("jax") if jax_module is None else jax_module
    rec = plan(cache_dir_, autotune=autotune, autotune_file=autotune_file, environ=environ, exact=exact)
    want_flag = autotune_flag(rec["autotune"], rec["autotune_file"])
    f = in_force(environ, jax)
    state = backend_state(jax)
    conflicts = []
    for what, have in (
        ("environment " + CACHE_DIR_VAR, f["cache_dir_env"]),
        ("jax.config jax_compilation_cache_dir", f["cache_dir_config"]),
    ):
        if have and os.path.abspath(have) != os.path.abspath(cache_dir_):
            conflicts.append(f"{what}={have} (requested {cache_dir_})")
    if f["pin"] and (want_flag is None or f["pin"] != xla_flags_autotune(want_flag)):
        conflicts.append(
            f"{XLA_FLAGS_VAR} autotune {f['pin']['mode']}={f['pin']['file']} (requested {want_flag or 'off'})"
        )
    if conflicts:
        raise gates.cannot_run(
            PccError("pcc.enable: a conflicting setting is already in effect: " + "; ".join(conflicts))
        )
    same = (f["cache_dir_env"] or f["cache_dir_config"]) and (
        want_flag is None or f["pin"] == xla_flags_autotune(want_flag)
    )
    if same:
        return {**rec, "applied_via": "already", "backend_state": state, "created": False}
    if state == "initialized":
        raise gates.cannot_run(
            PccError(
                "pcc.enable: the jax backend is already initialized, so the XLA_FLAGS autotune setting cannot take "
                "effect. Call pcc.enable() before jax initializes its backends, or export the environment variables "
                "from pcc.env() before starting the process."
            )
        )
    if state == "unknown":
        rec = {**rec, "words": list(rec["words"]) + [_word("backend_state", "unknown")]}
    created = False
    if makedirs and not os.path.isdir(cache_dir_):
        os.makedirs(cache_dir_, exist_ok=True)
        created = True
    for k, v in rec["exports"].items():
        environ[k] = v
    via = "environ"
    if jax is not None:
        for name, value in JAX_CONFIG.items():
            jax.config.update(name, cache_dir_ if value is None else value)
        via = "environ+jax.config"
    return {**rec, "applied_via": via, "backend_state": state, "created": created}


def identity_key(cache_dir_: str, autotune_file: Optional[str] = None) -> dict:
    """Hash the autotune file and cache listing to identify the executables used."""
    at_file = autotune_file_of(cache_dir_, autotune_file)
    out = {"autotune_sha256": None, "cache_listing_sha256": None, "n_cache_entries": 0}
    if os.path.isfile(at_file):
        with open(at_file, "rb") as fh:
            out["autotune_sha256"] = hashlib.sha256(fh.read()).hexdigest()
    if os.path.isdir(cache_dir_):
        skip = (
            os.path.basename(at_file)
            if os.path.dirname(os.path.abspath(at_file)) == os.path.abspath(cache_dir_)
            else None
        )
        names = sorted(n for n in os.listdir(cache_dir_) if n != skip)
        out["n_cache_entries"] = len(names)
        out["cache_listing_sha256"] = hashlib.sha256("\n".join(names).encode()).hexdigest()
    return out


def evidence_fields(record: Optional[Mapping] = None) -> dict:
    if not record:
        return {"jax_cache": "off", "autotune": "off", "via": None, "autotune_sha256": None, "cache_entries": 0}
    ident = identity_key(record["cache_dir"], record.get("autotune_file"))
    sha = ident["autotune_sha256"]
    return {
        "jax_cache": record["cache_dir"],
        "autotune": record["autotune"],
        "via": record.get("applied_via", "exports"),
        "autotune_sha256": sha[:12] if sha else None,
        "cache_entries": ident["n_cache_entries"],
    }
