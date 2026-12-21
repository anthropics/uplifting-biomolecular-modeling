"""Run the upstream binder design cookbook in one mode and write its outputs.

Calls ESMFold2Design().load() and then .design(), as in upstream's file, l.1285-1355. Modes other
than `off` install the optimizations on the imported module.

Usage, normally through launch.py:
    python -I -m ef2inv_opt.stock_design --mode off --cookbook FILE --pins stock/PINS.json --target-name NAME --seed S --out DIR
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Tuple
import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
import warnings

from . import (
    attention as AT,
    envproof,
    settings as S,
    det as D,
    evidence as EV,
    fastkit as FK,
    outputs as O,
    patches as PT,
    report as R,
    hardware as HW,
    upstream_fix as UF,
)
from .modes import CRITIC_MODELS_ATTR, KIT_SWITCH, MODES, SDK_STANDIN, kit_paths


def sha256_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def resolve_target(
    target_name: str, target_sequence: Optional[str], built_in: Dict[str, str]
) -> Tuple[str, Optional[str], str, str]:
    """Resolve the target name and sequence as in the cookbook's design_binder l.997-1005, with its error messages.

    Returns (target_name, target_sequence or None, "built-in" or "sequence", resolved sequence).
    """
    if target_name in built_in:
        if target_sequence is not None:
            raise ValueError(f"{target_name!r} is a preset target; omit target_sequence.")
        return target_name, None, "built-in", built_in[target_name]
    if not target_sequence:
        raise ValueError(f"{target_name!r} is not a preset target; provide target_sequence.")
    return target_name, target_sequence, "sequence", target_sequence


def prepare_arm_process(mode, kit_dir: Optional[str] = None) -> None:
    """Stub out `modal` and, except in mode `off`, prepend the kit's k/ directory to sys.path.

    Call this before importing any upstream code.
    """
    from . import _absent_sdk_stub

    have = sys.modules.get("modal")
    if have is not None and have is not _absent_sdk_stub:
        raise RuntimeError(
            f"modal is already imported from {getattr(have, '__file__', None)!r}, but the design "
            "process needs the kit's stub"
        )
    sys.modules["modal"] = _absent_sdk_stub
    if mode.is_kit:
        if not kit_dir:
            raise ValueError("this mode needs the kit's k/ directory (--kit-dir)")
        if kit_dir not in sys.path:
            sys.path.insert(0, kit_dir)


def import_cookbook(path: str, module_name: str):
    # The `modal` stub must be registered before the cookbook runs.
    if getattr(sys.modules.get("modal"), "__file__", None) != SDK_STANDIN:
        raise RuntimeError("the kit's stub for modal is not loaded. Call prepare_arm_process before import_cookbook")
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class ModelSwitchError(RuntimeError):
    """Raised when a chunk size or kernel backend setting did not take effect."""


def model_handles(app, attrs: Optional[Tuple[str, ...]] = None) -> List[Tuple[str, object]]:
    """Return (label, model) for each ESMFold2 model held in the app's dict attributes.

    A model held under several labels is listed once. `attrs` limits the search to those attributes.
    """
    out: List[Tuple[str, object]] = []
    seen: Dict[int, int] = {}
    for attr in sorted(vars(app)):
        if attrs is not None and attr not in attrs:
            continue
        d = getattr(app, attr)
        if (
            not isinstance(d, dict)
            or not d
            or not all(hasattr(m, "set_kernel_backend") and hasattr(m, "set_chunk_size") for m in d.values())
        ):
            continue
        for name in sorted(d):
            m = d[name]
            label = f"{attr}:{name}"
            if id(m) in seen:
                k = seen[id(m)]
                out[k] = (out[k][0] + "=" + label, m)
            else:
                seen[id(m)] = len(out)
                out.append((label, m))
    return out


def _named_modules(root):
    nm = getattr(root, "named_modules", None)
    return list(nm()) if callable(nm) else [("", root)]


def read_back_switches(label: str, model, chunk_size, kernel_backend) -> Tuple[int, List[str]]:
    """Check the model's chunk size and kernel backend, and return (n_checked, mismatches).

    Covers the same submodules as upstream's setters in modeling_esmfold2_experimental.py:577-588.
    """
    n = 0
    bad: List[str] = []
    named = [
        (a, getattr(model, a))
        for a in ("folding_trunk", "confidence_head", "structure_head")
        if getattr(model, a, None) is not None
    ]
    chunk_roots = [(a, r) for a, r in named if a != "structure_head"] or [("", model)]
    backend_roots = named or [("", model)]
    if kernel_backend != S.KERNEL_BACKEND_SHIPPED:
        want_cueq = kernel_backend == "cuequivariance"
        for prefix, root in backend_roots:
            for path, m in _named_modules(root):
                where = ".".join(x for x in (prefix, path) if x) or "<model>"
                if "_kernel_backend" in vars(m):
                    n += 1
                    if vars(m)["_kernel_backend"] != kernel_backend:
                        bad.append(
                            f"{label} {where} _kernel_backend={vars(m)['_kernel_backend']!r} "
                            f"expected={kernel_backend!r}"
                        )
                if "_use_kernels" in vars(m):
                    n += 1
                    if bool(vars(m)["_use_kernels"]) != want_cueq:
                        bad.append(
                            f"{label} {where} _use_kernels={vars(m)['_use_kernels']!r} expected={want_cueq!r} "
                            f"(backend {kernel_backend!r})"
                        )
    if chunk_size != S.CHUNK_SHIPPED:
        for prefix, root in chunk_roots:
            for path, m in _named_modules(root):
                where = ".".join(x for x in (prefix, path) if x) or "<model>"
                if "_chunk_size" in vars(m):
                    n += 1
                    if vars(m)["_chunk_size"] != chunk_size:
                        bad.append(f"{label} {where} _chunk_size={vars(m)['_chunk_size']!r} expected={chunk_size!r}")
    return n, bad


def _set_and_read_back(handles: List[Tuple[str, object]], chunk_size, kernel_backend) -> int:
    """Apply the given settings to each model, and raise if they don't take effect."""
    readback = 0
    bad: List[str] = []
    for label, m in handles:
        if chunk_size != S.CHUNK_SHIPPED:
            m.set_chunk_size(chunk_size)
        if kernel_backend != S.KERNEL_BACKEND_SHIPPED:
            m.set_kernel_backend(kernel_backend)
        n, b = read_back_switches(label, m, chunk_size, kernel_backend)
        readback += n
        bad += b
        if n == 0:
            bad.append(f'{label} has no module with a chunk size or kernel backend setting')
    if bad:
        raise ModelSwitchError('model setting not applied: ' + "; ".join(bad))
    return readback


def apply_model_switches(
    app,
    chunk_size,
    kernel_backend,
    arm: str,
    *,
    critic_chunk_size=S.CHUNK_SHIPPED,
    critic_kernel_backend=S.KERNEL_BACKEND_SHIPPED,
) -> Dict[str, object]:
    """Set the chunk size and kernel backend on the loaded models.

    Each `critic_*` argument applies only to the critic models, and is ignored if that setting is
    given for all models.
    """
    applied: Dict[str, object] = {}
    crit_chunk = critic_chunk_size if chunk_size == S.CHUNK_SHIPPED else S.CHUNK_SHIPPED
    crit_backend = critic_kernel_backend if kernel_backend == S.KERNEL_BACKEND_SHIPPED else S.KERNEL_BACKEND_SHIPPED
    every = chunk_size != S.CHUNK_SHIPPED or kernel_backend != S.KERNEL_BACKEND_SHIPPED
    critics_only = crit_chunk != S.CHUNK_SHIPPED or crit_backend != S.KERNEL_BACKEND_SHIPPED
    if not every and not critics_only:
        return applied
    if every:
        handles = model_handles(app)
        if not handles:
            raise ModelSwitchError(
                f'model setting not applied: no ESMFold2 model is loaded (chunk_size={chunk_size!r} '
                f'kernel_backend={S.kernel_backend_word(kernel_backend)})'
            )
        readback = _set_and_read_back(handles, chunk_size, kernel_backend)
        names = ",".join(label for label, _ in handles)
        if chunk_size != S.CHUNK_SHIPPED:
            applied["chunk_size"] = chunk_size
            print(
                f"[ef2inv-opt {arm}] MODEL-SWITCH chunk_size={chunk_size} on the loaded ESMFold2 models (shipped: "
                f"{S.SHIPPED_CALLS['chunk_size']}) models={len(handles)} names={names} readback={readback} scope=all",
                file=sys.stderr,
            )
        if kernel_backend != S.KERNEL_BACKEND_SHIPPED:
            applied["kernel_backend"] = kernel_backend
            print(
                f"[ef2inv-opt {arm}] MODEL-SWITCH kernel_backend={S.kernel_backend_word(kernel_backend)} on the "
                f"loaded ESMFold2 models (shipped: {S.SHIPPED_CALLS['kernel_backend']}) models={len(handles)} "
                f"names={names} readback={readback} scope=all",
                file=sys.stderr,
            )
    if critics_only:
        critics = model_handles(app, attrs=(CRITIC_MODELS_ATTR,))
        if not critics:
            raise ModelSwitchError(
                f'model setting not applied: no critic model is loaded in {CRITIC_MODELS_ATTR} '
                f'(critic_chunk_size={crit_chunk!r} critic_kernel_backend={S.kernel_backend_word(crit_backend)})'
            )
        readback = _set_and_read_back(critics, crit_chunk, crit_backend)
        names = ",".join(label for label, _ in critics)
        if crit_chunk != S.CHUNK_SHIPPED:
            print(
                f"[ef2inv-opt {arm}] MODEL-SWITCH chunk_size={crit_chunk} on the hero critic models (the stock arm's "
                f"setting; shipped: {S.SHIPPED_CALLS['chunk_size']}) models={len(critics)} names={names} "
                f"readback={readback} scope=critics",
                file=sys.stderr,
            )
        if crit_backend != S.KERNEL_BACKEND_SHIPPED:
            print(
                f"[ef2inv-opt {arm}] MODEL-SWITCH kernel_backend={S.kernel_backend_word(crit_backend)} on the hero "
                f"critic models (the stock arm's setting; shipped: {S.SHIPPED_CALLS['kernel_backend']}) "
                f"models={len(critics)} names={names} readback={readback} scope=critics",
                file=sys.stderr,
            )
    if critics_only:
        applied["critics"] = {
            "chunk_size": chunk_size if chunk_size != S.CHUNK_SHIPPED else crit_chunk,
            "kernel_backend": kernel_backend if kernel_backend != S.KERNEL_BACKEND_SHIPPED else crit_backend,
            "scope": {
                "chunk_size": "all"
                if chunk_size != S.CHUNK_SHIPPED
                else ("critics" if crit_chunk != S.CHUNK_SHIPPED else "shipped"),
                "kernel_backend": "all"
                if kernel_backend != S.KERNEL_BACKEND_SHIPPED
                else ("critics" if crit_backend != S.KERNEL_BACKEND_SHIPPED else "shipped"),
            },
        }
    return applied


def cannot_start(a, cause: str) -> int:
    """Report why this mode can't run, and return the exit code.

    Except in warm-up or mode `off`, the design then runs in mode `off` instead.
    """
    cause = " ".join(cause.split())
    if len(cause) > 500:
        cause = f"{cause[:250]} ... {cause[-250:]}"
    print(f"[ef2inv-opt {a.arm}] NOT ACTIVE: {cause}", file=sys.stderr)
    return 3 if a.warm_only or a.arm == "off" else S.CANNOT_START


def is_cuda_oom(err_text: str) -> bool:
    return "OutOfMemoryError" in err_text or "CUDA out of memory" in err_text


def oom_line(arm: str, n_tokens, n_design: int) -> str:
    """Return the error line for a CUDA out-of-memory failure."""
    kit = MODES[arm].kit_switch if arm in MODES else None
    pooled = kit is not None and isinstance(n_tokens, int) and FK.trunk_pool_wanted(kit, n_tokens)
    hint = (
        (
            f". At {FK.POOL_MAX_TOKENS} tokens or fewer, the trunk's CUDA graphs hold extra memory. Set "
            f"{FK.LEVERS_OFF_VAR}=ef2_stepgraph to run without them"
        )
        if pooled
        else ""
    )
    return (
        f'[ef2inv-opt {arm}] OUT OF MEMORY (CUDA) mode={arm} tokens={n_tokens} after {n_design} design fold(s){hint}.'
    )


def absent_setters(a):
    """Set default values for `chunk_size` and `kernel_backend` when the flags are absent.

    An argparse default would go through the type parsers, which accept only upstream's values.
    """
    for key, absent in (("chunk_size", S.CHUNK_SHIPPED), ("kernel_backend", S.KERNEL_BACKEND_SHIPPED)):
        if not hasattr(a, key):
            setattr(a, key, absent)
    return a


def _find_weights(repo: str) -> None:
    """Raise OSError unless all of a model's weight files are available."""
    from transformers.utils import cached_file

    try:
        cached_file(repo, "model.safetensors")
    except OSError:
        with open(cached_file(repo, "model.safetensors.index.json")) as f:
            for shard in set(json.load(f)["weight_map"].values()):
                cached_file(repo, shard)


def absent_scaling_model(BD, app):
    for name in app.scaling_critic_hf_paths:
        repo = f"biohub/{name}"
        try:
            _find_weights(repo)
            repo = BD.ESMFold2ExperimentalModel.config_class.from_pretrained(repo).esmc_id
            BD.ESMCForMaskedLM.config_class.from_pretrained(repo)
            _find_weights(repo)
        except OSError:
            return repo
    return None


def _check_checkpoints(refuse) -> None:
    """Make ESM-C and ESMFold2 loading reject renamed tensors.

    transformers only warns on unknown names and leaves those weights unloaded.
    """

    def checked(own, *args, **kw):
        model, missing, unexpected, *_ = loaded = own(*args, **kw)
        # Fast-base critics use only the distogram, so these weights may be missing.
        if "-Fast-base" in model.name_or_path:
            missing = [
                key for key in missing if not key.startswith(("structure_head.", "confidence_head.", "msa_encoder."))
            ]
        if missing and unexpected:
            refuse(
                f"{model.name_or_path} has tensor names that the pinned transformers fork doesn't recognize, so "
                f"{len(missing)} weights were not loaded ({min(missing)}, ...). Use a revision made for that fork, or "
                "restore the default weights with 'run.sh install --weights DIR'"
            )
        return loaded

    for module, name in (
        (AT.ESMC_MODULE, "ESMCModel"),
        (AT.ESMC_MODULE, "ESMCForMaskedLM"),
        ("transformers.models.esmfold2.modeling_esmfold2_experimental", "ESMFold2ExperimentalModel"),
    ):
        cls = getattr(sys.modules.get(module), name, None)
        if hasattr(cls, "_load_pretrained_model"):
            cls._load_pretrained_model = classmethod(functools.partial(checked, cls._load_pretrained_model.__func__))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run one design. run.sh starts this process.")
    ap.add_argument("--mode", dest="arm", required=True, choices=sorted(MODES))
    ap.add_argument("--cookbook", required=True)
    ap.add_argument("--pins", required=True)
    ap.add_argument(
        "--target-name", required=True, help='a preset target, or a name for the target given with --target-sequence'
    )
    ap.add_argument(
        "--target-sequence", default=None, help="the target's amino acid sequence, if --target-name is not a preset"
    )
    ap.add_argument(
        "--binder-len", type=int, default=None, help='binder length in residues (default: set by --binder-name)'
    )
    ap.add_argument(
        "--binder-name",
        default=None,
        help=f'a preset binder, whose length depends on the seed (default: {S.STOCK_BINDER_NAME})',
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-hotspot-ids", nargs="+", default=None, metavar="ID", help='target residues to bind (default: none)')
    ap.add_argument("--det", type=int, default=0)
    ap.add_argument(
        "--require-fast-env",
        type=int,
        default=0,
        choices=(0, 1),
        help=(
            '1 warns if the expected attention, MLP or rotary kernels are not in use (set by the launcher from '
            'EF2INV_REQUIRE_FAST_ENV)'
        ),
    )
    ap.add_argument("--batch-size", type=int, default=1, help='number of trajectories to run. design.fasta and design.pdb contain the first, and critics.json and trajectory.jsonl contain all of them')
    ap.add_argument(
        "--is-antibody",
        type=int,
        default=None,
        choices=(0, 1),
        help='whether the binder is an antibody (default: taken from the preset, or detected from --binder-sequence)',
    )
    ap.add_argument(
        "--epitope-contact-distance",
        type=float,
        default=12.0,
        help="the cookbook's design(epitope_contact_distance), l.1335",
    )
    ap.add_argument("--binder-sequence", default=None, help='starting binder sequence, with # at each position to design. If --binder-len is also given, the lengths must match')
    ap.add_argument("--use-scaling-critics", type=int, default=0, choices=(0, 1), help='1 also scores the design with the 15 scaling critics. Add their weights to HF_HOME first (default: 0)')
    ap.add_argument("--kit-dir", default=None)
    ap.add_argument(
        "--warm-only", action="store_true", help='load the models and fill the compile caches, without designing'
    )
    ap.add_argument(
        "--chunk-size",
        default=argparse.SUPPRESS,
        type=S.as_argparse_type(S.parse_chunk_size),
        help="chunk size for every ESMFold2 model: a positive integer, or 'none' for no chunking (default: 64)",
    )
    ap.add_argument(
        "--kernel-backend",
        default=argparse.SUPPRESS,
        type=S.as_argparse_type(S.parse_kernel_backend),
        help=(
            "kernel backend for every ESMFold2 model: fused, cuequivariance or None (default: the "
            "original script's choice)"
        ),
    )
    ap.add_argument(
        UF.FLAG,
        dest="upstream_fix",
        default=None,
        metavar="ID[,ID...]",
        help="comma-separated fixes from upstream_issues/ to apply, or 'none' (default: set by the mode)",
    )
    a = absent_setters(ap.parse_args(argv))
    problem = S.batch_size_problem(MODES[a.arm], a.batch_size)  # Modes other than `off` run one trajectory per process.
    if problem:
        print(problem, file=sys.stderr)
        return 2
    mode = MODES[a.arm]
    pins = json.load(open(a.pins))
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    # Stub `modal` and check the environment before any upstream import.
    try:
        prepare_arm_process(mode, a.kit_dir)
    except (ValueError, RuntimeError) as e:
        print(f"[ef2inv-opt] {e}", file=sys.stderr)
        return 2
    prefixes = pins["stock_environment"]["must_be_absent_prefixes"]
    allowed = {KIT_SWITCH: mode.kit_switch} if mode.kit_switch else None
    if allowed is not None and (os.environ.get(FK.LEVERS_OFF_VAR) or "").strip():
        allowed[FK.LEVERS_OFF_VAR] = os.environ[FK.LEVERS_OFF_VAR]
    proof = envproof.prove(prefixes, allowed, arm=a.arm)
    R.log(envproof.line(proof))
    if a.arm == "off":
        json.dump(proof, open(os.path.join(a.out, "stock_env_proof.json"), "w"), indent=1)
    if not proof["clean"]:
        return 3

    # Check that the cookbook matches the repository's vendored copy.
    model_opt = os.path.dirname(os.path.dirname(os.path.abspath(a.pins)))
    ref = os.path.join(model_opt, "stock", "src", "cookbook", "tutorials", "binder_design.py")
    got = sha256_file(a.cookbook)
    want = sha256_file(ref)
    if got != want:
        print(
            f'[ef2inv-opt {a.arm}] REFUSED the original script is not the pinned version: {a.cookbook} has '
            f'sha256 {got}, expected {want}',
            file=sys.stderr,
        )
        return 3

    cap = EV.LogCapture()
    import logging

    logging.getLogger().addHandler(cap)
    t_import = time.time()
    BD = import_cookbook(a.cookbook, "binder_design")
    logging.getLogger().addHandler(cap)  # Re-add the handler in case the import removed it.
    import torch

    t_import = time.time() - t_import
    bad = S.check_shipped(BD)
    if bad:
        print(f"[ef2inv-opt {a.arm}] REFUSED the original script's constants were changed: {bad}", file=sys.stderr)
        return 3
    overrides = {}
    # The launcher sets this variable to match the mode.
    if mode.is_kit and os.environ.get(KIT_SWITCH) != mode.kit_switch:
        print(
            f"[ef2inv-opt {a.arm}] REFUSED {KIT_SWITCH}={os.environ.get(KIT_SWITCH)!r} in this process, the "
            f"mode is {mode.kit_switch!r}",
            file=sys.stderr,
        )
        return 3
    user_switches = S.user_switches(mode, a.chunk_size, a.kernel_backend)
    try:
        kit_rec = FK.install(BD, mode, user_switches=user_switches) if mode.is_kit else FK.record_off()
    except FK.LeversOffError as e:
        print(f"[ef2inv-opt {a.arm}] REFUSED {e}", file=sys.stderr)
        return 3
    print(
        f"[ef2inv-opt {a.arm}] PATCH {kit_rec['name']} applied={kit_rec['applied']}"
        + (
            f" kit={kit_rec['kit']} sha={kit_rec['function_sha256'][:12]} hooks={','.join(kit_rec['hooks'])}"
            if kit_rec["applied"]
            else ""
        )
        + (f" levers_off={','.join(kit_rec['levers_off'])}" if kit_rec.get("levers_off") else ""),
        file=sys.stderr,
    )
    if not torch.cuda.is_available():
        print(f'[ef2inv-opt {a.arm}] REFUSED no CUDA device was found', file=sys.stderr)
        return 3
    fix_ids = UF.requested(a.upstream_fix)
    try:
        # Apply the requested upstream fixes before any model is built.
        fix_recs = UF.apply(
            fix_ids, model_opt, log=lambda m: print(f"[ef2inv-opt {a.arm}] {m}", file=sys.stderr, flush=True)
        )
    except Exception as e:  # noqa: BLE001
        print(
            f"[ef2inv-opt {a.arm}] NOT ACTIVE: {UF.NOT_APPLIED} ({UF.FLAG} "
            f"{','.join(fix_ids)}): {type(e).__name__}: {e}",
            file=sys.stderr,
        )
        return 3
    # ESM-C RoPE fix record, or None if the fix is off.
    rope_rec = next((r for r in fix_recs if r.get("name") == PT.ESMC_ROPE_NAME), None)
    rope_pin = rope_rec["impl"] if rope_rec else None

    def fast_env_problems(rec):  # Despite its name, --require-fast-env only reports problems.
        return AT.require_problems(rec, rope_pin=rope_pin) if a.require_fast_env else []

    device_name = torch.cuda.get_device_name(0)
    device_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
    smi_name, smi_mib, _ = HW.card()

    stock_factory = None  # Name of the cookbook's registered binder factory, if used.
    binder_len = a.binder_len
    if a.binder_sequence is not None and a.binder_name in BD.BINDER_PROMPT_FACTORIES:
        print(
            f"[ef2inv-opt {a.arm}] REFUSED --binder-name {a.binder_name!r} is a preset binder. Use either it or "
            "--binder-sequence, not both",
            file=sys.stderr,
        )
        return 3
    if binder_len is not None and getattr(BD.BINDER_PROMPT_FACTORIES.get(a.binder_name), "is_antibody", False):
        print(
            f"[ef2inv-opt {a.arm}] REFUSED --binder-name {a.binder_name!r} cannot be combined with --binder-len, "
            "because it sets its own length. Use one or the other",
            file=sys.stderr,
        )
        return 3
    if binder_len is None and a.binder_sequence is None:
        stock_factory = S.STOCK_BINDER_NAME if a.binder_name is None else a.binder_name
        if stock_factory not in BD.BINDER_PROMPT_FACTORIES:
            print(
                f'[ef2inv-opt {a.arm}] REFUSED --binder-name {stock_factory!r} is not a preset binder. Choose from '
                f'{sorted(BD.BINDER_PROMPT_FACTORIES)}',
                file=sys.stderr,
            )
            return 2
        # Same length that design() samples for this seed.
        binder_len = len(BD.BINDER_PROMPT_FACTORIES[stock_factory].sample(seed=a.seed).replace("|", ""))
    elif binder_len is None:
        binder_len = len(a.binder_sequence)
    try:
        st = S.for_run(
            binder_len,
            binder_name=stock_factory,
            batch_size=a.batch_size,
            is_antibody=a.is_antibody,
            epitope_contact_distance=a.epitope_contact_distance,
            use_scaling_critics=a.use_scaling_critics,
            binder_sequence=a.binder_sequence,
        )
    except ValueError as e:
        print(f"[ef2inv-opt {a.arm}] REFUSED {e}", file=sys.stderr)
        return 3
    try:
        target_name, target_sequence, target_route, target_seq = resolve_target(a.target_name, a.target_sequence, BD.TARGET_SEQUENCES)
    except ValueError as e:
        print(f"[ef2inv-opt {a.arm}] REFUSED target: {e}", file=sys.stderr)
        return 3
    if stock_factory is not None:
        binder_name = stock_factory
    elif a.binder_sequence is None:
        # Register a fixed-length binder prompt, which upstream's binder_design.py uses at l.1009-1020.
        binder_name = f"mb{st.binder_len}"
        BD.BINDER_PROMPT_FACTORIES[binder_name] = BD.PromptFactory(
            name=binder_name,
            template="{seq}",
            length_ranges={"seq": (st.binder_len, st.binder_len)},
            is_antibody=bool(st.is_antibody),
        )
    else:  # Start from the given binder sequence, as in the cookbook's l.1021-1028.
        binder_name = f"seq{st.binder_len}"
        BD.BINDER_PROMPT_FACTORIES.pop(binder_name, None)
    hotspots = [str(h) for h in a.target_hotspot_ids] if a.target_hotspot_ids else None
    n_tokens = len(target_seq) + st.binder_len
    # In `fast` and `big`, reject sizes that overflow the int32 offsets of upstream's fused pair-bias kernel.
    problem = S.pair_bias_int32_problem(a.arm, a.kernel_backend, st.batch_size, n_tokens)
    if problem:
        print(f"[ef2inv-opt {a.arm}] REFUSED {problem}", file=sys.stderr)
        json.dump({"before": {"refusals": [problem]}}, open(os.path.join(a.out, "activation.json"), "w"), indent=1)
        return 3
    case = {"target_name": target_name, "target_route": target_route, "target_len": len(target_seq), "target_sequence_sha256": hashlib.sha256(target_seq.encode()).hexdigest(),
            "binder_len": st.binder_len, "binder_factory": binder_name,
            "n_tokens": n_tokens, "seed": a.seed, "hotspots": hotspots}
    if a.binder_sequence is not None:
        case.update(
            {
                "binder_route": "sequence",
                "binder_sequence": a.binder_sequence,
                "binder_sequence_sha256": hashlib.sha256(a.binder_sequence.encode()).hexdigest(),
            }
        )

    t_load = time.time()

    def refuse(problem):
        print(f"[ef2inv-opt {a.arm}] REFUSED {problem}", file=sys.stderr)
        raise SystemExit(3)

    _check_checkpoints(refuse)
    app = BD.ESMFold2Design()
    app.load(use_scaling_critics=st.use_scaling_critics)
    if st.use_scaling_critics and (absent := absent_scaling_model(BD, app)):
        refuse(
            f"the scaling critics need {absent}, which is not in the weights folder or has no refs/main there. "
            "Download it to that folder, or turn off --use-scaling-critics"
        )
    # Skip the critic-only settings if the user disabled them.
    cmode = (
        dataclasses.replace(mode, critic_chunk_size=S.CHUNK_SHIPPED, critic_kernel_backend=S.KERNEL_BACKEND_SHIPPED)
        if FK.ablated(BD, FK.CRITIC_LEVER)
        else mode
    )
    critic_switches = cmode.critic_switches(a.chunk_size, a.kernel_backend)
    try:  # Set the chunk size and kernel backend before enabling the kit.
        model_switches = apply_model_switches(app, a.chunk_size, a.kernel_backend, a.arm, critic_chunk_size=cmode.critic_chunk_size, critic_kernel_backend=cmode.critic_kernel_backend)
    except RuntimeError as e:  # Also catches the RuntimeError raised when the kernel backend's library is missing.
        return cannot_start(a, str(e))
    torch.cuda.synchronize()
    t_load = time.time() - t_load
    R.log(R.ready_line(time.time() - t_start, None, t_load))
    det_rec = D.apply(D.level(a.det))
    # Upstream needs this addmm dtype patch to run on the pinned library versions, even in mode `off`.
    patch_rec = PT.apply()
    print(
        f"[ef2inv-opt {a.arm}] PATCH {patch_rec['name']} applied={patch_rec['applied']} "
        f"sha={patch_rec['function_sha256'][:12]}",
        file=sys.stderr,
    )
    patch_recs = [patch_rec, kit_rec] + ([rope_rec] if rope_rec else [])
    esmcs = {
        id(m): m
        for m in [getattr(app, "esmc_model", None)]
        + [
            getattr(m, "_esmc", None)
            for m in list(app.inversion_models.values()) + list(getattr(app, "hf_critic_models", {}).values())
        ]
        if m is not None
    }
    attn_rec = AT.read(esmc_models=list(esmcs.values()), det=det_rec)
    warnings.simplefilter("ignore", ResourceWarning)  # Restore Python's default, which an imported library changes.
    attn_rec["require_fast_env"] = bool(a.require_fast_env)
    attn_rec["esmc_rope_pin"] = rope_pin
    attn_rec["upstream_fix"] = UF.ids_of(fix_recs)
    sentences = fast_env_problems(attn_rec)
    info_line = AT.guard_ruling(sentences, a.arm)
    R.log(R.attn_line(AT.words(attn_rec), attn_rec, bool(a.require_fast_env)))
    if info_line:
        R.log(info_line); attn_rec["fast_env_report_only"] = sentences
    if a.arm == "off":
        proof["attention"] = attn_rec
        json.dump(proof, open(os.path.join(a.out, "stock_env_proof.json"), "w"), indent=1)
    counter = None
    before = {}
    if mode.is_kit:
        if getattr(app, "_fast_kit_tokens", None) is not None:
            print(
                f'[ef2inv-opt {a.arm}] REFUSED F7 the optimizations were already enabled before the design',
                file=sys.stderr,
            )
            return 3
        try:
            import ef2_autograd_kernels as agk
        except Exception as e:
            return cannot_start(a, f"the kit's kernels could not be imported: {e!r}")
        before = EV.probe_before(a.arm, agk=agk, torch=torch)
        if before["refusals"]:
            json.dump({"before": before}, open(os.path.join(a.out, "activation.json"), "w"), indent=1)
            return cannot_start(a, "; ".join(before["refusals"]))
        BD._FROM_COMMAND = True  # Skip the checks that only a user's own script needs.
        BD._BINDER_LEN = st.binder_len
        # Reserve 7 MiB per binder residue for the ESM-C RoPE fix's gradients.
        BD._FIX_BYTES = st.binder_len * (7 << 20) if rope_rec else 0
        counter = EV.KernelCounter()
        counter.install(agk, list(app.inversion_models.values()), torch)
        try:
            app._enable_fast_kit(n_tokens)  # Enable now so that `fold_observed` below wraps the kit's fold function.
        except Exception as e:  # noqa: BLE001
            print(traceback.format_exc(), file=sys.stderr)
            json.dump(
                {"before": before, "enable_error": f"{type(e).__name__}: {e}"},
                open(os.path.join(a.out, "activation.json"), "w"),
                indent=1,
            )
            return cannot_start(
                a, f"the optimizations could not be enabled for {n_tokens} tokens: {type(e).__name__}: {e}"
            )
    else:
        agk = None
    names_by_id = {id(m): n for n, m in app.inversion_models.items()}
    names_by_id.update({id(m): n for n, m in app.hf_critic_models.items()})
    calls = []
    orig_fold = BD.fold_and_get_distogram  # Unless the mode is `off`, this is already the kit's wrapper.

    def fold_observed(model, *args, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = orig_fold(model, *args, **kw)
        torch.cuda.synchronize()
        w = time.perf_counter() - t0
        conf = bool(kw.get("calculate_confidence", False))
        loops = kw.get("num_loops", 0)
        calls.append(
            {
                "k": len(calls),
                "kind": "critic" if loops == 3 else "design",
                "wall_s": round(w, 6),
                "tokens": n_tokens,
                "confidence": conf,
                "num_loops": loops,
                "num_sampling_steps": kw.get("num_sampling_steps"),
                "model": names_by_id.get(id(model)),
            }
        )
        return r

    BD.fold_and_get_distogram = fold_observed

    if a.warm_only:
        # Warm up with one fold per inversion model. Avoid no_grad, since the kit would flag the grad-mode change.
        target_one_hot = BD.sequence_to_one_hot(target_seq)  # [1, L, vocab], as in upstream's file, l.215-222.
        logits = BD.build_initial_soft_sequence_logits("#" * st.binder_len, 1)
        design_soft = torch.softmax(logits.detach().cuda(), dim=-1)
        firsts = {}
        for name, m in app.inversion_models.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            orig_fold(
                m,
                target_seq,
                target_one_hot,
                design_soft,
                num_loops=1,
                num_sampling_steps=1,
                calculate_confidence=False,
                seed=a.seed,
            )
            torch.cuda.synchronize()
            firsts[name] = round(time.perf_counter() - t0, 3)
        # Repeat the forward and backward calls of upstream's run_step (l.1046-1101) per inversion
        # model to fill the JIT caches.
        with torch.device("cuda"):
            # Build the score mask as in the cookbook's design loop at l.1040, 1085.
            score_mask = BD.build_gradient_mask("#" * st.binder_len, 1).sum(dim=-1) > 0
        steps = {}
        for name, m in app.inversion_models.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lg = logits.detach().to("cuda").requires_grad_(True)
            fr = orig_fold(
                m,
                target_seq,
                target_one_hot,
                torch.softmax(lg, dim=-1),
                num_loops=1,
                num_sampling_steps=1,
                calculate_confidence=False,
                seed=a.seed,
            )
            sl = BD.compute_structure_losses(
                fr["distogram_logits"],
                st.binder_len,
                target_sequence=target_seq,
                target_hotspot_ids=hotspots,
                epitope_contact_distance=st.epitope_contact_distance,
            )["total_loss"]
            torch.autograd.grad(sl.mean(), lg)
            with BD.seed_context(a.seed):
                pl = BD.compute_esmc_pseudoperplexity_nll(
                    esmc_model=app.esmc_model,
                    binder_design=torch.softmax(lg, dim=-1),
                    score_mask=score_mask,
                    batch_size=BD.LM_LOSS_BATCH_SIZE,
                    n_passes=BD.LM_MASK_PASSES,
                )
            torch.autograd.grad(pl.mean(), lg)
            del fr, sl, pl, lg
            torch.cuda.synchronize()
            steps[name] = round(time.perf_counter() - t0, 3)
        w = {
            "arm": a.arm,
            "import_s": round(t_import, 3),
            "load_s": round(t_load, 3),
            "first_folds_s": firsts,
            "first_steps_s": steps,
            "n_tokens": n_tokens,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "device": device_name,
        }
        json.dump(w, open(os.path.join(a.out, "warm_result.json"), "w"), indent=1)
        with open(os.path.join(a.out, "run.log"), "w") as f:
            f.write(cap.text() + "\n")
        print(
            f"[ef2inv-opt {a.arm}] WARM import_s={w['import_s']} load_s={w['load_s']} "
            f"first_folds_s={firsts} first_steps_s={steps}",
            file=sys.stderr,
        )
        return 0

    torch.cuda.reset_peak_memory_stats()
    t_design = time.time()
    err = None
    try:
        seqs, trajectory, results = app.design(target_name=target_name, target_sequence=target_sequence, binder_name=binder_name, binder_sequence=a.binder_sequence,
                                               seed=a.seed, target_hotspot_ids=hotspots, **st.design_kwargs())
    except Exception as e:
        err = traceback.format_exc()
        seqs = trajectory = results = None
        cause = f"{type(e).__name__}: {e}"
        modules = [frame.f_globals.get("__name__", "") for frame, _ in traceback.walk_tb(e.__traceback__)]
        in_triton = any(name.startswith("triton.") for name in modules)
        raised_in = next(name for name in reversed(modules) if not name.startswith(("torch", "numpy", "cuda.")))
        bad_input = "selected zero positions" in cause  # The original also refuses a binder without a #.
        in_kit = raised_in.startswith(("ef2_", "opt_core")) and raised_in != "ef2_state_guard" and not bad_input
        if mode.is_kit and "CUDA error" in cause:  # This process can't use the GPU again.
            print(err, file=sys.stderr)
            return cannot_start(a, cause)
    torch.cuda.synchronize()
    t_design = time.time() - t_design
    peak_alloc_b, peak_reserved_b = R.cuda_peaks(torch)
    for line in R.peak_lines(a.target_name, a.seed, peak_alloc_b, peak_reserved_b):
        R.log(line)
    peak_gib = peak_alloc_b / (1024**3)
    log_text = cap.text()
    with open(os.path.join(a.out, "run.log"), "w") as f:
        f.write(log_text + "\n")
    if err:
        n_design = sum(1 for c in calls if c["kind"] == "design")
        print(
            f'[ef2inv-opt {a.arm}] the design failed after {n_design} design '
            f'fold(s) (last call: {(calls[-1] if calls else None)}):\n'
            f'{err}',
            file=sys.stderr,
        )
        oom = is_cuda_oom(err)
        if oom:
            print(oom_line(a.arm, n_tokens, n_design), file=sys.stderr)
        json.dump(
            {
                "error": err,
                "exit_reason": ("cuda_oom" if oom else "exception"),
                "case": case,
                "proof": proof,
                "overrides": overrides,
                "model_switches": model_switches,
                "patches": patch_recs,
                "upstream_fix": fix_recs,
                "attention": attn_rec,
                "design_folds_before_failure": n_design,
                "last_call": (calls[-1] if calls else None),
                "calls": calls,
            },
            open(os.path.join(a.out, "run.json"), "w"),
            indent=1,
        )
        O.write_steps(os.path.join(a.out, "steps.jsonl"), calls)
        # Mode `off` avoids kit kernels and usually needs less memory than `exact` or `fast`.
        if mode.is_kit and (a.arm != "big" if oom else in_triton):
            return cannot_start(a, cause if oom else f"a Triton kernel failed with {cause}")
        return cannot_start(a, cause) if in_kit and not oom else 4

    STEPS = BD.STEPS
    TMIN = BD.TEMPERATURE_MIN
    # Recompute the temperatures that binder_design.py used, following the file's schedule, l.1132-1134.
    temps = {s: TMIN + (1 - TMIN) * (0.5 * (1 + math.cos(math.pi * ((s + 1) / STEPS)))) for s in range(STEPS)}
    design_calls = [c for c in calls if c["kind"] == "design"]
    reps = {i: c["model"] for i, c in enumerate(design_calls)}
    n_traj = O.write_trajectory(os.path.join(a.out, "trajectory.jsonl"), trajectory, temps, reps)
    O.write_steps(os.path.join(a.out, "steps.jsonl"), calls)
    binder_seq = seqs[0].split("|")[-1]
    O.write_fasta(os.path.join(a.out, "design.fasta"), a.target_name, target_seq, binder_seq)
    crit_rows = O.write_critics(os.path.join(a.out, "critics.json"), results, a.out)
    first = results[0] if results else None
    if first is None or first.get("complex") is None:
        print(f'[ef2inv-opt {a.arm}] the first critic model returned no structure', file=sys.stderr)
        return 4
    O.write_complex(os.path.join(a.out, "design.pdb"), os.path.join(a.out, "design.cif"), first["complex"])
    steady = sorted(c["wall_s"] for c in design_calls[len(design_calls) // 2 :]) if design_calls else []
    per_step = [t.get("time") for t in trajectory.values()]
    timing = {
        "import_s": round(t_import, 3),
        "load_s": round(t_load, 3),
        "design_s": round(t_design, 3),
        "wall_s": round(time.time() - t_start, 3),
        "n_design_folds": len(design_calls),
        "n_critic_folds": len(calls) - len(design_calls),
        "fold_wall_first_s": design_calls[0]["wall_s"] if design_calls else None,
        "first_calls_s": [design_calls[0]["wall_s"]] + ([c["wall_s"] for c in calls if c["kind"] == "critic"][:1])
        if design_calls
        else [],
        "fold_wall_steady_median_s": (steady[len(steady) // 2] if steady else None),
        "step_time_median_s": (sorted(per_step)[len(per_step) // 2] if per_step else None),
        "step_time_steady_median_s": (sorted(per_step[len(per_step) // 2 :])[len(per_step) // 4] if per_step else None),
        "peak_allocated_gib_process": round(peak_gib, 3),
        "peak_reserved_gib_process": round(peak_reserved_b / (1024**3), 3),
        "peak_allocated_gib_steps_max": max(
            (t.get("peak_allocated_gib", 0) for t in trajectory.values()), default=None
        ),
    }
    act = {"before": before}
    rc = 0
    if mode.is_kit:
        try:
            import ef2_pppl_graph

            pf = ef2_pppl_graph.stats
        except Exception:
            pf = None
        after = EV.collect_after(
            a.arm,
            BD,
            app,
            counter,
            log_text,
            agk=agk,
            n_tokens=n_tokens,
            pppl_stats_fn=pf,
            n_steps=n_traj,
            critic_switches=critic_switches,
            user_switches=user_switches,
            batch_size=st.batch_size,
        )
        act["after"] = after
        for rec in after.get("levers") or []:
            R.log(R.lever_line(rec))
        R.log(R.evidence_line(after, a.arm))
        if EV.may_be_wrong(after):
            print(f"[ef2inv-opt {a.arm}] REFUSED after the design: {after['refusals']}", file=sys.stderr)
            rc = 3
        elif lost := EV.lost_optimizations(after):
            R.log(
                f"WARNING: {a.arm} mode couldn't use some optimizations, so this run was slower"
                f"{'' if a.arm == 'exact' else ' and may have given a different design'}. "
                f"Cause: {'; '.join(lost)}."
            )
    else:
        lines = EV.stock_lever_lines(log_text)
        act["stock_lever_lines"] = lines
        if lines:
            print(
                f"[ef2inv-opt off] REFUSED the log shows that the kit's optimizations ran in mode off: {lines[:5]}",
                file=sys.stderr,
            )
            rc = 3
        else:
            R.log(R.evidence_line({"applied": True, "fallback": [], "refusals": [], "events": []}, "off"))
    json.dump(act, open(os.path.join(a.out, "activation.json"), "w"), indent=1)
    run = {
        "arm": a.arm,
        "mode": {
            "name": mode.name,
            "kit_switch": mode.kit_switch,
            "levers": mode.levers,
            "numerics_class": mode.numerics_class,
        },
        "cookbook": {"path": os.path.abspath(a.cookbook), "sha256": got, "module": BD.__name__},
        "settings": st.as_dict(),
        "shipped_constants": {k: getattr(BD, k) for k in S.SHIPPED_CONSTANTS},
        "overrides": overrides,
        "model_switches": model_switches,
        "case": case,
        "det": {"level": D.level(a.det), "applied": det_rec},
        "patches": patch_recs,
        "upstream_fix": fix_recs,
        "attention": attn_rec,
        "launch": {
            "proof": proof,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": device_name,
            "nvidia_smi_memory_total_mib": smi_mib,
            "torch_total_mib": device_mib,
            "argv": sys.argv[1:],
            "isolated": bool(sys.flags.isolated),
        },
        "stock_patch": "upstream_bug_0002" if patch_rec["applied"] else None,
        "stock_patch_function_sha256": patch_rec["function_sha256"] if patch_rec["applied"] else None,
        "weights": {
            "hf_home": os.environ.get("HF_HOME"),
            "snapshots": {repo: w.get("snapshot_commit") for repo, w in (pins.get("weights") or {}).items()},
            "pin_note": 'checked against stock/PINS.json at launch. Other checkpoints are reported as NOT PINNED',
        },
        "timing": timing,
        "n_trajectory_rows": n_traj,
        "best_sequence": seqs[0],
        "binder_sequence": binder_seq,
        "critics": [{k: r[k] for k in ("critic_name", "iptm", "final_loss")} for r in crit_rows],
        "design_structure": "critic 0 (" + str(crit_rows[0]["critic_name"]) + ") complex",
        "exit_code": rc,
    }
    json.dump(run, open(os.path.join(a.out, "run.json"), "w"), indent=1)
    pdb_sha = hashlib.sha256(open(os.path.join(a.out, "design.pdb"), "rb").read()).hexdigest()
    last = trajectory[max(trajectory)] if trajectory else {}
    loss = O._num(last.get("total_loss"))  # A list if the batch has several trajectories.
    R.log(R.run_summary_line(a.target_name, a.seed, n_tokens, n_traj, timing, loss[0] if isinstance(loss, list) else loss, crit_rows[0].get("iptm"), pdb_sha))
    return rc


if __name__ == "__main__":
    sys.exit(main())
