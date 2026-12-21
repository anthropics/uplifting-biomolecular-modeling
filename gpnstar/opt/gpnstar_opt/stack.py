"""Check, enable and report the GPN-Star optimizations in the current process.

Among other checks, activation fails if gpn or transformers differs from its pin. The optimizations
are applied to a model already on the GPU, before its first forward.
"""

from __future__ import annotations

import atexit
import contextlib
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
from importlib import metadata
from typing import Dict, List, Optional

from opt_core import report as core

from . import registry, report
from ._names import EXIT_NOT_ACTIVE, LEVERS, MODE, TAG

CARDS = {
    "NVIDIA H100 80GB HBM3": ("h100", 81559),
    "NVIDIA H100 PCIe": ("h100", 81559),
    "NVIDIA A100-SXM4-80GB": ("a100", 81920),
    "NVIDIA A100 80GB PCIe": ("a100", 81920),
    "NVIDIA A100-SXM4-40GB": ("a100", 40960),
    "NVIDIA A100-PCIE-40GB": ("a100", 40960),
}
# GPU class by (compute capability, total MiB), used when PINS.json lists no GPUs.
CARD_CAPABILITY = {("9.0", 81559): "h100", ("8.0", 81920): "a100", ("8.0", 40960): "a100"}
CARD_MIB_TOLERANCE = 0.03
# Checked against the pins in stock/PINS.json.
STACK_PINS = ("torch", "transformers", "numpy", "huggingface_hub", "safetensors", "accelerate")


class ActivationError(RuntimeError):
    """Raised when the mode cannot be activated."""


def _fresh_state(exit_registered: bool = False) -> Dict:
    return {
        "report": None,
        "armed": False,
        "patches": [],
        "engaged": [],
        "handles": [],
        "kv": {k: 0 for k in report.KV_ROUTES},
        "kv_started": {},
        "kv_reason": {},
        "kv_first_ms": {},
        "kv_last": None,
        "kvcheck": {"pairs": 0, "rejects": 0},
        "seen_shapes": {},
        "exit_registered": exit_registered,
        "compile_line_done": False,
    }


_STATE: Dict = _fresh_state()


def probe_gpu_nvidia_smi() -> Optional[dict]:
    """Return name, memory, compute capability and driver of GPU 0 from nvidia-smi, or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    vis = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if vis in ("-1",) or (vis == "" and "CUDA_VISIBLE_DEVICES" in os.environ):
        return None
    row = [c.strip() for c in out.stdout.strip().splitlines()[0].split(",")]
    if len(row) < 4:
        return None
    name, mib, cc, driver = row[0], row[1], row[2], row[3]
    try:
        mib = int(float(mib))
    except ValueError:
        mib = None
    return {
        "name": name,
        "mib": mib,
        "cc": cc,
        "sm": "sm" + cc.replace(".", ""),
        "driver": driver,
        "source": "nvidia-smi",
    }


def probe_gpu_torch(device=0) -> Optional[dict]:
    """Return name, memory and compute capability of `device` from torch, if already imported."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        p = torch.cuda.get_device_properties(device)
    except Exception:  # noqa: BLE001
        return None
    cc = f"{p.major}.{p.minor}"
    return {
        "name": p.name,
        "mib": int(p.total_memory // (1024 * 1024)),
        "cc": cc,
        "sm": f"sm{p.major}{p.minor}",
        "driver": None,
        "source": "torch",
    }


def probe_gpu() -> Optional[dict]:
    """Probe the GPU, preferring nvidia-smi until CUDA is initialized.

    Querying torch initializes CUDA, which locks in CUDA_VISIBLE_DEVICES and makes forking unsafe.
    """
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        return probe_gpu_torch()
    return probe_gpu_nvidia_smi() or probe_gpu_torch()


def pins_card_table(pins: Optional[dict] = None):
    """Return two tables of GPU classes, keyed by name and by (compute capability, MiB)."""
    try:
        g = (pins if pins is not None else registry.load_pins()).get("gpus") or {}
    except (OSError, ValueError):
        g = {}
    if not g:
        return dict((n, c[0]) for n, c in CARDS.items()), dict(CARD_CAPABILITY)
    names, caps = {}, {}
    for key, ent in g.items():
        if not isinstance(ent, dict) or not ent.get("sm"):
            continue
        cls = ent.get("class") or key
        digits = str(ent["sm"]).replace("sm_", "").replace("sm", "")
        cc = f"{digits[:-1]}.{digits[-1]}" if len(digits) >= 2 else digits
        if ent.get("memory_mib") is not None:
            caps[(cc, int(ent["memory_mib"]))] = cls
        for n in [ent.get("name")] + list(ent.get("also") or []):
            if n:
                names[n] = cls
    return names, caps


def card_gate(gpu: Optional[dict], environ=None, pins: Optional[dict] = None) -> dict:
    """Return the GPU class and a note if the GPU is not recognized.

    `environ` is unused.
    """
    if not gpu:
        return {"class": None, "words": []}
    words = []
    cls = None
    name, mib, cc = gpu.get("name"), gpu.get("mib"), gpu.get("cc")
    names, caps = pins_card_table(pins)
    if name in names:
        cls = names[name]
    else:
        for (want_cc, want_mib), c in caps.items():
            if cc == want_cc and mib and abs(mib - want_mib) <= CARD_MIB_TOLERANCE * want_mib:
                cls = c
                break
    if cls is None:
        words.append(core.word("gpu_class", "untested", report.token(name), f"{mib}MiB", gpu.get("sm")))
    return {"class": cls, "words": words}


def dist_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def warn_of_other_transformers() -> None:
    try:
        have, want = dist_version("transformers"), registry.load_pins()["pins"]["transformers"]
    except (OSError, ValueError, KeyError):
        return
    if have and have.split("+")[0] != want:
        report.warning(
            f"transformers is {have}, but gpn requires {want}. Install that version. With some other versions the "
            "model loads with random weights, even without gpnstar_opt"
        )


def archive_sources(archive_path: str, package_dir: str = "src/gpn") -> dict:
    """Map each package file in the bundled upstream archive to its SHA-256."""
    import tarfile

    out = {}
    with tarfile.open(archive_path, "r:gz") as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            parts = m.name.split("/", 1)
            if len(parts) < 2 or not parts[1].startswith(package_dir + "/"):
                continue
            top = package_dir.rstrip("/").split("/")[-1]
            out[top + "/" + parts[1][len(package_dir) + 1 :]] = hashlib.sha256(t.extractfile(m).read()).hexdigest()
    return out


def stock_archive_path(pins: Optional[dict] = None) -> str:
    """Return the path of the bundled upstream gpn archive."""
    up = ((pins or {}).get("upstream") or {}).get("gpn") or {}
    name = os.path.basename(up.get("archive") or ((pins or {}).get("archive") or {}).get("file") or "gpn-stock.tar.gz")
    return os.path.join(registry.tree_home(), "stock", name)


def archive_identity(dist, pins: Optional[dict], archive_path: Optional[str] = None) -> dict:
    """Check whether the installed gpn files match the bundled upstream archive."""
    pins = pins or {}
    archive = archive_path or stock_archive_path(pins)
    rec = {"ok": False, "reason": None, "n_files": 0, "archive": archive, "modified": [], "missing": []}
    want_sha = (pins.get("archive") or {}).get("sha256")
    if not os.path.isfile(archive):
        rec["reason"] = f"unverified:archive_absent:{os.path.basename(archive)}"
        return rec
    if not want_sha:
        rec["reason"] = "unverified:no_archive_checksum"
        return rec
    got = sha256_of(archive)
    if got != want_sha:
        rec["reason"] = f"unverified:archive_sha256:{got[:12]}!={want_sha[:12]}"
        return rec
    package_dir = (((pins.get("upstream") or {}).get("gpn") or {}).get("package_dir")) or "src/gpn"
    try:
        sources = archive_sources(archive, package_dir)
    except (OSError, ValueError) as e:
        rec["reason"] = f"unverified:archive_unreadable:{type(e).__name__}"
        return rec
    except Exception as e:  # noqa: BLE001
        rec["reason"] = f"unverified:archive_unreadable:{type(e).__name__}"
        return rec
    if not sources:
        rec["reason"] = "unverified:no_package_files_in_archive"
        return rec
    for rel, want in sorted(sources.items()):
        p = str(dist.locate_file(rel))
        if not os.path.exists(p):
            rec["missing"].append(rel)
        elif sha256_of(p) != want:
            rec["modified"].append(rel)
        else:
            rec["n_files"] += 1
    if rec["modified"] or rec["missing"]:
        rec["reason"] = (
            "differs:modified="
            + ",".join(rec["modified"][:5])
            + (";missing=" + ",".join(rec["missing"][:5]) if rec["missing"] else "")
        )
        return rec
    rec["ok"] = True
    return rec


def gpn_install(pins: Optional[dict] = None, archive_path: Optional[str] = None) -> dict:
    """Return the installed gpn version and the commit it corresponds to.

    A non-VCS install counts as the pinned commit if its files match the bundled archive.
    """
    rec = {"version": dist_version("gpn"), "commit": None, "route": None, "detail": None, "archive": None}
    try:
        d = metadata.distribution("gpn")
    except metadata.PackageNotFoundError:
        return rec
    if pins is None:
        try:
            pins = registry.load_pins()
        except (OSError, ValueError):
            pins = {}
    raw = None
    try:
        raw = d.read_text("direct_url.json")
    except (OSError, ValueError):
        raw = None
    kind, url = "no_direct_url", None
    if raw:
        try:
            j = json.loads(raw)
        except ValueError:
            j = {}
        url = j.get("url")
        if "vcs_info" in j and (j["vcs_info"] or {}).get("commit_id"):
            rec["commit"] = j["vcs_info"]["commit_id"]
            rec["route"] = "vcs"
            rec["detail"] = url
            return rec
        kind = "archive_url" if "archive_info" in j else ("dir_url" if "dir_info" in j else "unknown_direct_url")
    ident = archive_identity(d, pins, archive_path)
    rec["archive"] = ident
    if ident["ok"]:
        rec["commit"] = ((pins.get("upstream") or {}).get("gpn") or {}).get("commit")
        rec["route"] = "archive"
        rec["detail"] = (
            f"{kind}; {ident['n_files']} installed files byte-identical to {os.path.basename(ident['archive'])}"
        )
    elif (ident["reason"] or "").startswith("differs:"):
        rec["route"] = "differs"
        rec["detail"] = ident["reason"]
    else:
        rec["route"] = f"{kind}:{ident['reason']}"
        rec["detail"] = url
    return rec


def gpn_gate(g: dict, pins: dict, want_commit: str) -> tuple:
    """Check the installed gpn against the pinned commit and return (errors, notes)."""
    refusals, words = [], []
    up = (pins.get("upstream") or {}).get("gpn") or {}
    if g.get("version") is None:
        refusals.append(
            "gpn is not installed. Install it from the archive in gpnstar/stock/ with pip install --no-deps"
        )
    elif g.get("route") == "differs":
        refusals.append(
            f"the installed gpn {g['version']} has modified or missing files ({g.get('detail')}). Reinstall it from "
            "the archive in gpnstar/stock/ with pip install --no-deps, or unset GPNSTAR_OPT to keep your changes"
        )
    elif g.get("commit") is None:
        if up.get("version") and g["version"] != up["version"]:
            refusals.append(
                f"gpn {g['version']} is installed, but {up['version']} (commit {want_commit[:8]}) is required. The "
                f"installed commit is unknown ({g.get('route')})"
            )
        else:
            words.append(core.word("gpn_commit", "unrecorded", report.token(g.get("route"))))
    elif g["commit"] != want_commit:
        refusals.append(
            f"gpn was installed from commit {g['commit'][:12]}, but the optimizations require commit "
            f"{want_commit[:12]}. Reinstall it from the archive in gpnstar/stock/ with pip install --no-deps"
        )
    return refusals, words


def stack_versions() -> dict:
    v = {n: dist_version(n) for n in STACK_PINS}
    v["gpn"] = dist_version("gpn")
    return v


def gates(*, need_gpu: bool = True, dry_run: bool = False, environ=None) -> dict:
    """Check the GPU, installed packages and PINS.json without applying anything."""
    environ = os.environ if environ is None else environ
    refusals: List[str] = []
    words: List[str] = []
    gpu = probe_gpu() if need_gpu else None
    if dry_run and gpu is None:  # If nvidia-smi fails, ask torch.
        with contextlib.suppress(ImportError, OSError):
            import torch  # noqa: F401
        gpu = probe_gpu_torch()
    if need_gpu and gpu is None:
        refusals.append("no CUDA device was found. The optimizations require an NVIDIA GPU")
    try:
        pins = registry.load_pins()
    except (OSError, ValueError) as e:
        pins = {}
        words.append(core.word("pins", "unreadable", type(e).__name__))
    card = card_gate(gpu, environ, pins or None)
    words += card["words"]
    want_commit = registry.gpn_commit()
    g = gpn_install(pins)
    r_gpn, w_gpn = gpn_gate(g, pins, want_commit)
    refusals += r_gpn
    words += w_gpn
    versions = stack_versions()
    want = dict(pins.get("pins") or {})
    refuse_on = pins.get("refuse_on") if isinstance(pins.get("refuse_on"), dict) else {}
    drift = []
    for n in STACK_PINS:
        have, w = versions.get(n), want.get(n)
        if not w:
            continue
        base = (have or "").split("+")[0]
        if have is None or base != str(w).split("+")[0]:
            if n == "transformers" or refuse_on.get(n) == "version":
                refusals.append(
                    f"{n} is {have or 'not installed'}, but gpn requires {w}"
                    + (
                        (
                            ". Install that version. With some other versions the model loads with random weights, "
                            "even without gpnstar_opt"
                        )
                        if n == "transformers"
                        else ""
                    )
                )
            else:
                drift.append(f"{n}:{have or 'missing'}!={w}")
    if drift:
        words.append(core.word("versions", "untested", *drift))
    bad = registry.cross_check(pins) if pins else []
    if bad:
        refusals.append("stock/PINS.json disagrees with gpnstar_opt: " + "; ".join(bad))
    return {
        "refusals": refusals,
        "words": words,
        "gpu": gpu,
        "card": card["class"],
        "versions": versions,
        "gpn": g,
        "pins_ok": not drift and not bad,
        "gpn_commit8": (g["commit"] or want_commit)[:8] if g["version"] else want_commit[:8],
    }


def tf32_state() -> Optional[bool]:
    """Return whether fp32 CUDA matmuls use TF32, or None if unknown.

    The legacy `allow_tf32` flag is read last, because it can raise once `fp32_precision` has been set.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    for owner in (getattr(getattr(torch.backends, "cuda", None), "matmul", None), torch.backends):
        try:
            p = getattr(owner, "fp32_precision", None) if owner is not None else None
        except Exception:  # noqa: BLE001
            p = None
        if p is not None and str(p) in ("tf32", "ieee"):
            return str(p) == "tf32"
    try:
        return bool(torch.backends.cuda.matmul.allow_tf32)
    except Exception:  # noqa: BLE001
        return None


def status() -> dict:
    rep = _STATE["report"]
    if rep is None:
        return {"active": False, "reason": "enable() has not run in this process"}
    out = dict(rep)
    out["kv"], out["kvcheck"], out["engaged"] = (
        dict(_STATE["kv"]),
        dict(_STATE["kvcheck"]),
        [dict((k, v) for k, v in r.items() if k != "model") for r in _STATE["engaged"]],
    )
    return out


def _base_report(g: dict) -> dict:
    return {
        "active": False,
        "mode": MODE,
        "word": MODE,
        "levers": list(LEVERS),
        "gpu": g.get("gpu"),
        "card": g.get("card") or ("untested" if g.get("gpu") else None),
        "mib": (g.get("gpu") or {}).get("mib"),
        "torch": (g.get("versions") or {}).get("torch"),
        "transformers": (g.get("versions") or {}).get("transformers"),
        "gpn_commit8": g.get("gpn_commit8"),
        "words": list(g.get("words") or []),
        "model_label": None,
        "model_key": None,
        "reason": None,
        "tf32": None,
    }


def activate(
    *, dry_run: bool = False, strict: bool = False, trigger: Optional[str] = None, arm: bool = True, environ=None
) -> dict:
    """Run the checks and, unless `dry_run`, activate the mode if they pass.

    With `arm`, also patch upstream gpn. Later calls without `dry_run` reuse the cached report.
    """
    environ = os.environ if environ is None else environ
    prev = _STATE["report"]
    if prev is not None and not dry_run:
        if prev.get("active"):
            if arm and not _STATE["armed"]:
                _arm()
            return prev
        if strict:
            raise ActivationError(prev.get("reason") or "not active")
        return prev
    # With a trigger such as GPNSTAR_OPT, skip the GPU check, since apply() warns instead.
    g = gates(need_gpu=trigger is None, dry_run=dry_run, environ=environ)
    rep = _base_report(g)
    rep["trigger"] = trigger
    if dry_run:
        rep["dry_run"] = True
        rep["would_refuse"] = "; ".join(g["refusals"]) or None
        _dry_run_weights(rep)
        report.emit(report.dry_run_line(rep))
        return rep
    if g["refusals"]:
        rep["reason"] = "; ".join(g["refusals"])
        report.emit(report.not_active_line(rep["reason"]))
        _STATE["report"] = rep
        if strict:
            raise ActivationError(rep["reason"])
        return rep
    rep["active"] = True
    _STATE["report"] = rep
    if arm:
        _arm()
    return rep


def _dry_run_weights(rep: dict) -> None:
    """Add the primary checkpoint's hash check to a dry-run report."""
    key = registry.PRIMARY
    ck = registry.checkpoint(key)
    snap = registry.snapshot_dir(key)
    if not os.path.isdir(snap):
        rep["words"].append(core.word("weights", "unchecked", f"no_snapshot:{key}"))
        return
    bad = weights_mismatch(ck, snap)
    if bad is None:
        rep["words"].append(core.word("weights", "unchecked", f"no_checksums:{key}"))
    elif bad:
        rep["would_refuse"] = (
            ((rep.get("would_refuse") + "; ") if rep.get("would_refuse") else "")
            + "the model files failed verification: "
            + "; ".join(bad)
        )
    elif registry.has_other_settings(snap):
        rep["words"].append(core.word("weights", "unchecked", "other_json_files"))
    elif registry.has_other_default(snap):
        rep["words"].append(core.word("weights", "ok_by_path_only", key))
    else:
        rep["words"].append(core.word("weights", "ok", key))


def sha256_of(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def weights_mismatch(ck: dict, snap: str) -> Optional[List[str]]:
    if not ck.get("files"):
        return None
    bad, read = [], registry.load_pins()["weights_layout"]["required_files"]
    for rel, ent in ck["files"].items():
        if not any(fnmatch.fnmatch(rel, pattern) for pattern in read):
            continue
        p = os.path.join(snap, rel)
        if not os.path.isfile(p):
            bad.append(f"{rel}: not found in {snap}")
            continue
        d = sha256_of(p)
        if ent.get("sha256") and d != ent["sha256"]:
            bad.append(f"{rel}: sha256 is {d[:12]}, expected {ent['sha256'][:12]}")
    return bad


def disable() -> dict:
    """Remove the upstream patches and reporting hooks, and forget the activation.

    Models already optimized keep their optimizations.
    """
    n_arm = 0
    for p in _STATE["patches"]:
        try:
            if p.state == "installed":
                p.restore()
                n_arm += 1
            elif p.disarm():
                n_arm += 1
        except Exception:  # noqa: BLE001
            pass
    auto = sys.modules.get("gpnstar_opt._autoload")
    finder = getattr(auto, "FINDER", None) if auto is not None else None
    if finder is not None and getattr(finder, "armed", False):
        finder.armed = False
        try:
            finder.remove()
        except Exception:  # noqa: BLE001
            pass
        n_arm += 1
    n_hooks = 0
    for h in _STATE["handles"]:
        try:
            h.remove()
            n_hooks += 1
        except Exception:  # noqa: BLE001
            pass
    n_models = len(_STATE["engaged"])
    rec = {"active": False, "arm": n_arm, "hooks": n_hooks, "models": n_models, "levers": "kept"}
    _STATE.update(_fresh_state(_STATE["exit_registered"]))
    report.emit_verbose(report.removed_line(n_arm, n_hooks, n_models))
    return rec


# Upstream inference wrappers in gpn.star.inference.
WRAPPERS = ("MLMforVEPModel", "MLMforLogitsModel", "ModelCenterEmbedding")
TRIGGER = "gpn.star.inference"


def _arm() -> None:
    """Patch the wrapper constructors and other upstream functions, now or on import."""
    if _STATE["armed"]:
        return
    from opt_core.autoload import patch_attr_at_import
    from ._upstream import one_row_each, warn_of_missing_data

    sites = [(TRIGGER, f"{cls}.__init__", _make_init_wrapper) for cls in WRAPPERS]
    sites += [
        (TRIGGER, "execute_inference", one_row_each),
        ("gpn.star.data", "GenomeMSA.get_msa", warn_of_missing_data),
    ]
    for module, attr, wrap in sites:
        p = patch_attr_at_import(
            module, attr, wrap, tag=TAG, name=f"the {attr.split('.')[0]} hook", exit_not_active=EXIT_NOT_ACTIVE
        )
        p.install()
        _STATE["patches"].append(p)
    _STATE["armed"] = True


DEDUP_MIN_TOKENS = 512  # Skipping deduplication is faster below this many tokens (B * L).


def _make_init_wrapper(original):
    """Wrap a constructor to move the inner model to the GPU and optimize it."""

    def __init__(self, *a, **kw):
        original(self, *a, **kw)
        if not _STATE["armed"]:  # disable() has been called.
            return
        inner = getattr(self, "model", None)
        engaged = False
        try:
            import torch

            if inner is not None:
                try:
                    dev = next(inner.parameters()).device
                except StopIteration:
                    dev = None
                if dev is not None and dev.type != "cuda" and torch.cuda.is_available():
                    inner.to(torch.device("cuda", torch.cuda.current_device()))
                try:
                    apply(inner, rep=_STATE["report"], path=a[0] if a else kw.get("model_path"), allow_cpu=True)
                except ActivationError as e:
                    _refuse_in_process(str(e))
                engaged = True
        except ImportError:
            engaged = False
        if not engaged:
            handle = self.register_forward_pre_hook(_engage_hook, with_kwargs=True)
            self._gpnstar_opt_engage = handle

    __init__._opt_core_wrapped = True
    return __init__


def _refuse_in_process(reason: str):
    report.emit(report.not_active_line(reason, f"mode={MODE}"))
    sys.stderr.flush()
    sys.stdout.flush()
    sys.exit(EXIT_NOT_ACTIVE)


def _engage_hook(wrapper, args, kwargs):
    h = getattr(wrapper, "_gpnstar_opt_engage", None)
    if h is not None:
        h.remove()
        wrapper._gpnstar_opt_engage = None
    inner = getattr(wrapper, "model", None)
    if inner is None:
        _refuse_in_process(
            f"{type(wrapper).__name__} has no .model attribute to optimize. This version of gpn is not supported"
        )
    try:
        apply(inner, rep=_STATE["report"])
    except ActivationError as e:
        _refuse_in_process(str(e))
    return None


def _same_folder(a, b) -> bool:
    return os.path.isdir(a) and os.path.isdir(b) and os.path.samefile(a, b)


def _model_identity(model, path=None) -> dict:
    cfg = getattr(model, "config", None)
    name = str(path) if path else getattr(cfg, "_name_or_path", None) or getattr(cfg, "name_or_path", None)
    rev = getattr(cfg, "_commit_hash", None)
    key = registry.resolve(name) if name else None
    snap = None
    if name and os.path.isdir(str(name)):
        snap = str(name)
    elif key is not None:
        cand = registry.snapshot_dir(key)
        snap = cand if os.path.isdir(cand) else None
    return {"name": name, "rev": rev, "key": key, "snapshot": snap}


def apply(model, rep: Optional[dict] = None, path=None, allow_cpu: bool = False) -> dict:
    """Optimize a GPN-Star model in place.

    The model must already be on the GPU.
    """
    import torch

    rep = rep if rep is not None else (_STATE["report"] or {})
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        raise ActivationError("the model has no parameters")
    if dev.type != "cuda" and not allow_cpu:
        raise ActivationError(f"the model is on {dev}. To optimize it, move it to the GPU first with model.cuda()")
    ident = _model_identity(model, path)
    gpu = probe_gpu_torch(dev)  # The model may not be on GPU 0.
    card = card_gate(gpu)
    words = card["words"] + [w for w in rep.get("words") or [] if not w.startswith(("gpu_class=", "weights="))]
    if ident["key"] is None:
        words.append(core.word("weights", "unpinned", registry.label(None, ident["name"], ident["rev"])))
    else:
        m = registry.models()[ident["key"]]
        if ident["rev"] and ident["rev"] != m["revision"]:
            words.append(core.word("weights", "revision", f"{ident['rev'][:8]}!={m['revision'][:8]}"))
        ck, snap = registry.checkpoint(ident["key"]), ident["snapshot"]
        bad = weights_mismatch(ck, ident["snapshot"]) if ident["snapshot"] else None
        if bad:
            raise ActivationError("the model files failed verification: " + "; ".join(bad))
        if bad is None:
            words.append(core.word("weights", "unchecked", "no_checksums" if ident["snapshot"] else "no_snapshot_dir"))
        elif not _same_folder(getattr(model.config, "phylo_dist_path", None) or "", os.path.join(snap, "phylo_dist")):
            words.append(core.word("weights", "unchecked", "other_phylo_dist"))
        elif registry.has_other_settings(snap):
            words.append(core.word("weights", "unchecked", "other_json_files"))
        elif not path or _model_identity(model)["name"] != ident["name"]:
            words.append(core.word("weights", "unchecked", "loaded_by_caller"))
    if dev.type != "cuda":
        report.warning(
            "no CUDA device was found, so the model runs the original code, without the speedup. "
            + " ".join(["Results can differ slightly from a GPU's.", *words])
        )
        return {}
    from . import shadow

    if not isinstance(shadow.core_model(model), shadow.GPNStarModel):
        raise ActivationError(
            "expected a GPNStarForMaskedLM or GPNStarModel from gpn, got "
            f"{type(model).__module__}.{type(model).__name__}"
        )
    shadow.attach(model, _add_levers)
    if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        report.warning(
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no "
            "error. On those GPUs, request a whole GPU."
        )
    tf32 = tf32_state()
    rec = {
        "model_key": ident["key"],
        "model_label": registry.label(ident["key"])
        if ident["key"]
        else registry.label(None, ident["name"], ident["rev"]),
        "device": str(dev),
        "levers": list(LEVERS),
        "tf32": tf32,
    }
    rep = dict(
        rep,
        **{
            "model_label": rec["model_label"],
            "model_key": rec["model_key"],
            "words": words,
            "active": True,
            "levers": list(LEVERS),
            "word": MODE,
            "mode": MODE,
            "tf32": tf32,
        },
    )
    rep.update(gpu=gpu, card=card["class"] or "untested", mib=gpu["mib"])
    if rep.get("torch") is None:
        rep["torch"] = torch.__version__
    if rep.get("transformers") is None:
        rep["transformers"] = dist_version("transformers")
    if rep.get("gpn_commit8") is None:
        rep["gpn_commit8"] = (gpn_install().get("commit") or registry.gpn_commit())[:8]
    _STATE["report"] = rep
    report.emit(report.active_line(rep))
    for ln in report.lever_lines(LEVERS):
        report.emit_verbose(ln)
    _STATE["engaged"].append(rec)
    if not _STATE["exit_registered"]:
        atexit.register(_kv_exit_line)
        _STATE["exit_registered"] = True
    return dict(rec)


def _add_levers(shadow) -> None:
    """Apply the `exact` optimizations and out-of-memory retry to `shadow`."""
    from .accel import colattn
    from .accel.api import _patch_in_place

    if colattn._pv_kernel is None:
        report.warning(
            f"{colattn._TRITON['why']}, so column attention runs without its Triton kernels (slower, same output)."
        )
    _memory_guard(_patch_in_place(shadow))
    if _STATE["report"]:
        _STATE["handles"] += [
            shadow.register_forward_pre_hook(_pre_hook, with_kwargs=True),
            shadow.register_forward_hook(_kv_hook, with_kwargs=True),
        ]


def kv_state(model) -> dict:
    """Return the K/V implementation in use and its validation counts."""
    from . import shadow
    from .accel.patches import kv_mode_report

    r = kv_mode_report(shadow.of(model))
    used = r.get("last_mode_used")
    route = {"dedup": "dedup", "p3b": "unifiedkv", "sdedup": "dedup"}.get(used)
    overrides = r.get("override_per_stock_rows") or {}
    if route is None or used in (None, "None"):
        route = (
            "stock"
            if any(str(v) == "stock" for v in overrides.values())
            else {"dedup": "dedup", "p3b": "unifiedkv"}.get(r.get("configured"), "none")
        )
    rejects = sum(int(v) for v in (r.get("reject_counts") or {}).values())
    return {"route": route, "pairs": len(r.get("validation_log") or []), "rejects": rejects, "raw": r}


def _memory_guard(model) -> None:
    """On out-of-memory, free the extra K/V buffers and retry with upstream's projections."""
    import torch

    inner = model.forward
    if getattr(inner, "_gpnstar_opt_memory_guard", False):
        return

    def forward(*args, **kwargs):
        try:
            return inner(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            from .accel.patches import core_model

            stt = getattr(core_model(model), "_exact_state", None)
            B, L, shape = _batch_shape(args, kwargs)
            if stt is None or B is None or not stt.clade_species:
                raise
            m_stock = B * L * len(stt.clade_species)
            if (stt.memory_fallbacks or {}).get(m_stock, 0) >= 2:
                raise  # This shape already uses upstream's projections.
        # Retry outside the except block so the failed attempt's tensors are freed.
        from .accel.patches import _memory_fallback

        stt.kv_shape_used = B, L  # The failed forward may not have recorded its shape.
        _memory_fallback(stt, m_stock, where="forward pass")
        _STATE["kv_reason"][shape] = "memory"
        try:
            return inner(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            report.emit(
                report.error_line(
                    f"out of GPU memory at batch shape {shape}, even with the original key/value projections. Use a "
                    "smaller batch size, or set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before starting."
                )
            )
            raise

    forward._gpnstar_opt_memory_guard = True
    model.forward = forward


def _entered_through_dynamo(max_depth: int = 120) -> bool:
    """Return whether a torch.compile wrapper is on the call stack."""
    import sys as _sys

    f = _sys._getframe(1)
    n = 0
    while f is not None and n < max_depth:
        co = f.f_code
        qual = getattr(co, "co_qualname", co.co_name)
        if co.co_filename.replace("\\", "/").endswith("_dynamo/eval_frame.py") and (
            "TorchDynamoContext" in qual or "OptimizedModule" in qual or "OptimizeContext" in qual
        ):
            return True
        f = f.f_back
        n += 1
    return False


def _compile_notice() -> None:
    """Print the compile status once, on the first forward under torch.compile."""
    if _STATE.get("compile_line_done"):
        return
    if not _entered_through_dynamo():
        return
    _STATE["compile_line_done"] = True
    report.emit(report.compile_line("compiled" if _compiled_caller() else "eager"))


def _compiled_caller() -> bool:
    """Return whether any dynamo-compiled frame has run in this process."""
    try:
        from torch._dynamo.utils import counters

        return (
            int((counters.get("stats") or {}).get("calls_captured", 0)) > 0
            or int(sum((counters.get("frames") or {}).values())) > 0
        )
    except Exception:  # noqa: BLE001
        return False


def _batch_shape(args, kwargs):
    ids = kwargs.get("input_ids") if isinstance(kwargs, dict) else None
    if ids is None:
        for a in list(args) + (list(kwargs.values()) if isinstance(kwargs, dict) else []):
            if hasattr(a, "shape") and getattr(a, "dim", lambda: 0)() >= 2:
                ids = a
                break
    if ids is None:
        return None, None, "unknown"
    B, L = int(ids.shape[0]), int(ids.shape[1])
    return B, L, f"{B}x{L}"


def _pre_hook(model, args, kwargs):
    """Disable dedup for small batch shapes before their first forward."""
    try:
        _compile_notice()
        B, L, shape = _batch_shape(args, kwargs)
        if shape in _STATE["kv_started"]:
            return None
        import time as _time

        if B is not None and B * L < DEDUP_MIN_TOKENS:
            try:
                from .accel.patches import core_model

                stt = getattr(core_model(model), "_exact_state", None)
            except Exception:  # noqa: BLE001
                stt = None
            if stt is not None and stt.dedup is True and stt.clade_species:
                m_stock = B * L * len(stt.clade_species)
                if stt.mode_override is None:
                    stt.mode_override = {}
                if stt.mode_override.get(m_stock) is None:
                    stt.mode_override[m_stock] = "p3b"
                    _STATE["kv_reason"][shape] = "small_batch"
        try:
            import torch

            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        _STATE["kv_started"][shape] = _time.perf_counter()
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001  # Never let this hook break the forward.
        pass
    return None


def _kv_hook(model, args, kwargs, out):
    """Report which K/V implementation ran, after the first forward of each batch shape."""
    try:
        B, L, shape = _batch_shape(args, kwargs)
        if shape in _STATE["seen_shapes"]:
            return None
        import time as _time

        try:
            import torch

            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        t0 = _STATE["kv_started"].get(shape)
        first_ms = None if t0 is None else (_time.perf_counter() - t0) * 1000.0
        ks = kv_state(model)
        _STATE["seen_shapes"][shape] = ks["route"]
        if ks["route"] in _STATE["kv"]:
            _STATE["kv"][ks["route"]] += 1
        _STATE["kvcheck"] = {"pairs": ks["pairs"], "rejects": ks["rejects"]}
        reason = _STATE["kv_reason"].get(shape) or (
            "kvcheck" if ks["route"] in ("dedup", "unifiedkv", "stock") else "none"
        )
        try:
            from .accel.patches import core_model

            stt = getattr(core_model(model), "_exact_state", None)
            mf = getattr(stt, "memory_fallbacks", None) or {}
            if B is not None and stt is not None and stt.clade_species and (B * L * len(stt.clade_species)) in mf:
                reason = "memory"
        except Exception:  # noqa: BLE001
            pass
        _STATE["kv_last"] = ks
        _STATE["kv_first_ms"][shape] = first_ms
        report.emit_verbose(
            report.kv_line(
                ks["route"],
                ks["pairs"],
                ks["rejects"],
                shape,
                first_ms=first_ms,
                reason=reason,
                compile=_compiled_caller(),
            )
        )
    except Exception:  # noqa: BLE001  # Never let reporting break the forward.
        pass
    return None


def _kv_exit_line():  # noqa: D401
    """At exit, print a K/V summary over all batch shapes."""
    try:
        ks = _STATE.get("kv_last") or {"route": None, "pairs": 0, "rejects": 0}
        routes = set(_STATE["seen_shapes"].values())
        route = ks["route"] if len(routes) <= 1 else ("dedup" if "dedup" in routes else ks["route"])
        report.emit_verbose(
            report.kv_line(
                route, ks["pairs"], ks["rejects"], "all", first_ms=None, reason="none", compile=_compiled_caller()
            )
        )
    except Exception:  # noqa: BLE001
        pass


def _reset_for_tests() -> None:
    _STATE.update(_fresh_state(_STATE["exit_registered"]))
