"""Run upstream's `complexa generate` unmodified in a child process (mode `off`).

Kit paths and disallowed variables are removed from the environment, and a probe process checks that
it is clean before launch.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from opt_core import manifest as core_manifest
from opt_core import process as core_process
from opt_core import report as core_report

from . import (
    ActivationError,
    inputs as _inputs,
    manifest as _manifest,
    modes,
    outputs as _outputs,
    report as _report,
    settings as _settings,
    stack,
)

PROOF_FILE = "stock_env_proof.json"
DESIGN_LOG = "design.log"
CKPT_KEYS = ("ckpt_path", "ckpt_name", "autoencoder_ckpt_path")
DATA_PATH_ENV = (
    "MODEL_OPT", "MODEL_OPT_STATE", stack.ENV_UPSTREAM, stack.ENV_WEIGHTS, "COMPLEXA_INIT", "COMMUNITY_MODELS_PATH",
    "DATA_PATH", "AF2_DIR", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "USE_V2_COMPLEXA_ARCH", "CUDA_VISIBLE_DEVICES",
    "PYTORCH_CUDA_ALLOC_CONF", "PYTHONPATH",
)  # The environment check records which of these are set.
OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "CUDA error: out of memory")


class StockError(RuntimeError):
    """Raised when the environment probe exits without a result."""


def _is_kit_path(p: str) -> bool:
    ap = os.path.realpath(p) if p else ""
    roots = [os.path.realpath(os.path.join(stack.tree_home(), "opt")), os.path.realpath(stack.package_dir())]
    return bool(p) and any(ap == r or ap.startswith(r + os.sep) for r in roots)


def clean_env(
    base: Optional[dict] = None,
    export: Optional[dict] = None,
    keep_kit_paths: bool = False,
    cwd: str = ".",
) -> Tuple[dict, dict]:
    """Return (env, removed) for `base` with disallowed variables and kit paths removed.

    Modes other than `off` set `keep_kit_paths` so that this package loads ahead of any older
    installed copy.
    """
    base = dict(os.environ if base is None else base)
    p = stack.pins()["stock_environment"]
    prefixes, keep = tuple(p["must_be_absent_prefixes"]), set(p.get("must_be_absent_except") or [])
    removed: Dict[str, List[str]] = {"variables": [], "pythonpath": []}
    env = {}
    for k, v in base.items():
        if k in stack.PACKAGE_ENV or k in stack.INTERPRETER_ENV or (k.startswith(prefixes) and k not in keep):
            removed["variables"].append(k)
            continue
        env[k] = v
    # Make PYTHONPATH entries absolute, since the child runs in another directory.
    pp = [os.path.abspath(e) for e in env.get("PYTHONPATH", "").split(os.pathsep) if e]
    kept = [e for e in pp if keep_kit_paths or not _is_kit_path(e)]
    removed["pythonpath"] = [e for e in pp if e not in kept]
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)
    if not (os.path.exists(".") and os.path.samefile(cwd, ".")):
        # Leave ~ and $ORIGIN entries as they are, since bash and the loader expand them.
        for name in {"PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH"} & env.keys():
            env[name] = os.pathsep.join(
                e if e.startswith(("/", "~", "$ORIGIN", "${ORIGIN}")) else os.path.realpath(e)
                for e in env[name].split(os.pathsep)
                if e not in ("", ".")
            )
        if env.get("AF2_DIR"):
            env["AF2_DIR"] = _inputs.absolute(env["AF2_DIR"])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k, v in (export or {}).items():
        env[k] = str(v)
    removed["variables"].sort()
    return env, removed


def core_root() -> str:
    """Return the directory containing the imported `opt_core` package."""
    import opt_core

    return os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))


def env_proof(env: dict, python: Optional[str] = None, cwd: Optional[str] = None) -> dict:
    """Run a probe process to check that `env` is clean, and return the result."""
    if python is None:
        try:
            python = stack.console_script().get("interpreter") or sys.executable
        except ActivationError:
            python = sys.executable
    prefixes = list(stack.pins()["stock_environment"]["must_be_absent_prefixes"])
    code = (
        "import json, os, sys\n"
        "held = sorted(m for m in sys.modules if m == 'complexa_opt' or m.startswith('complexa_opt.'))\n"
        f"sys.path.insert(0, {core_root()!r})\n"
        "from opt_core import stock_proof as sp\n"
        f"p = sp.env_proof(env_absent={prefixes!r}, kit_dirs=[], module_prefixes=[m for m in held if m not in "
        f"{list(stack.PTH_MODULES)!r}])\n"
        f"pkg = os.path.realpath({stack.package_dir()!r})\n"
        "p['kit_dirs_on_path'] = sorted(e for e in sys.path if e and os.path.exists(e) and (os.path.realpath(e) "
        "== pkg or os.path.realpath(e).startswith(pkg + os.sep)))\n"
        "p['pth_modules'] = held\n"
        f"p['pth_modules_declared'] = {list(stack.PTH_MODULES)!r}\n"
        "p['ok'] = bool(p['ok']) and not p['kit_dirs_on_path'] and set(held) <= set(p['pth_modules_declared'])\n"
        f"p['present'] = sorted(k for k in os.environ if k in {list(DATA_PATH_ENV)!r})\n"
        "p['sys_path'] = [e for e in sys.path[1:] if e]\n"
        "print(json.dumps(p))\n"
    )
    r = subprocess.run([python, "-c", code], env=env, cwd=cwd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise StockError(f"couldn't check the Python environment (exit code {r.returncode}): {r.stderr.strip()[-800:]}")
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise StockError(
            f"couldn't check the Python environment. Unexpected output: {r.stdout[-300:]!r} {r.stderr[-300:]!r}"
        ) from None


def env_clean_line(proof: dict, removed: dict) -> str:
    """Format the log line that reports the environment check result."""
    from opt_core import stock_proof as sp

    if not proof.get("ok"):
        extra = sorted(set(proof.get("pth_modules") or []) - set(proof.get("pth_modules_declared") or []))
        return (
            f"{_report.PREFIX} ERROR: mode off needs a clean Python environment. Check what your PYTHONPATH, "
            f"sitecustomize and .pth files load at startup. Details: {sp.violations_sentence(proof)}"
            + (f", unexpected kit modules {extra}" if extra else "")
        )
    names = removed["variables"] + [f"PYTHONPATH:{e}" for e in removed["pythonpath"]]
    return (
        f"{_report.PREFIX} ENV-CLEAN ok ({len(names)} variables removed: {','.join(names) or 'none'}; proof: "
        f"{sp.clean_sentence(proof)} autoload={','.join(proof.get('autoload_armed') or []) or 'none'} "
        f"pth_modules={','.join(proof.get('pth_modules') or []) or 'none'} "
        f"torch_preloaded={proof['torch_loaded_before_proof']}; present: "
        f"{','.join(proof.get('present') or []) or 'none'})"
    )


def note_ignored(removed: dict) -> None:
    if ignored := [k for k in removed["variables"] if k not in stack.PACKAGE_ENV + stack.INTERPRETER_ENV]:
        _report.emit(f"{_report.PREFIX} NOTE this run ignores these environment variables: {', '.join(ignored)}")


def _log_has(log_path: str, markers: Sequence[str]) -> bool:
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            tail = fh.read()[-20000:]
    except OSError:
        return False
    return any(m in tail for m in markers)


def _weights_paths(config, config_path: str, weights_dir: str, overrides: Sequence[str]) -> Dict[str, str]:
    """Return the checkpoint paths that the user set in upstream's YAML files, or else those in `weights_dir`."""
    usual = {"ckpt_path": weights_dir, "autoencoder_ckpt_path": os.path.join(weights_dir, "complexa_ae.ckpt")}
    if config:
        written = config.items_ex(resolve=False, keys=list(usual))
    else:  # Hydra couldn't read the config here, so this can only warn.
        text = Path(config_path).read_text("utf-8") if os.path.isfile(config_path) else ""
        written = re.findall(r"(?m)^((?:autoencoder_)?ckpt_path): *['\"]?([^\s'\"]+)", text)
    named = {
        key: f"'{key}: {path}'"
        for key, path in written
        if str(path).removesuffix("complexa_ae.ckpt").rstrip("/") not in ("./ckpts", "${oc.env:CKPT_PATH}", weights_dir)
        and not _settings.last_value(overrides, key)
    }
    if not named:
        return usual
    said = f"{' and '.join(named.values())} in Proteina-Complexa's YAML config"
    with contextlib.suppress(Exception):  # A file may be missing, or a path may need a variable that isn't set.
        paths = {key: os.path.join(stack.upstream_home(), config[key]) for key in named}
        files = [Path(path, config.ckpt_name if key == "ckpt_path" else "") for key, path in paths.items()]
        readable = all(file.is_file() and file.stat().st_size and os.access(file, os.R_OK) for file in files)
        if readable and all(map(os.path.exists, paths.values())):
            _report.emit(f"{_report.PREFIX} NOTE this run follows {said}, instead of CKPT_PATH.")
            return usual | paths
    _report.emit(
        f"{_report.PREFIX} WARNING: this run loads its weights from CKPT_PATH, because it couldn't use a checkpoint "
        f"set by {said}. To use others, add {' '.join(f'++{key}=<absolute path>' for key in named)}"
    )
    return usual


def _checkpoint_settings(config, tokens: Sequence[str]) -> Dict[str, str]:
    """Return the checkpoint settings in `tokens`, and any `ckpt_name` that the user set in upstream's YAML files."""
    written = config.items_ex(resolve=False, keys=["ckpt_name"]) if config else ()
    tokens = [*(f"{key}={name}" for key, name in written if name != "complexa.ckpt"), *tokens]
    return {key: value for key in CKPT_KEYS if (value := _settings.last_value(tokens, key))}


def compose(
    *,
    console_script: str,
    config_path: str,
    weights_dir: str,
    item: Optional[str] = None,
    entry: Optional[dict] = None,
    overrides: Sequence[str] = (),
    config=None,
    cwd: str = ".",
) -> List[str]:
    """Return the child's argv, with the caller's overrides last so that they take precedence."""
    jobs, job = _settings.jobs_of(overrides, config_path)
    # Omit --verbose when running several jobs, since it limits upstream to one.
    verbose = ["--verbose"] if jobs == 1 or job is not None else []
    # Early Python 3.12 releases can't parse --verbose between the config path and the overrides.
    argv = [console_script, "generate", *verbose, config_path]
    if item is not None:
        # Drop upstream's targets so `entry` isn't merged with one of the same name.
        argv.append(f"~{_inputs.TARGET_CFG}")
        argv += _inputs.overrides(item, entry or {})
    elif "target_path" not in " ".join(map(str, overrides)):
        # Give a built-in target's full path, since another run in `cwd` may remove the link from `_assets_in`.
        with contextlib.suppress(Exception):
            name = config.generation.dataloader.dataset.task_name
            path = config.generation.target_dict_cfg[name].target_path
            if path.startswith("./assets/") and re.fullmatch(r"[\w-]+", name, re.ASCII):
                file, local = Path(stack.upstream_home(), path), Path(cwd, path)
                has_targets = Path(cwd, "assets").is_symlink() or os.path.lexists(Path(cwd, "assets", "target_data"))
                own_copy = (has_targets or local.exists()) and local.resolve() != file.resolve()
                if file.exists() and not own_copy and "${" not in str(file):
                    argv.append(_inputs.overrides(name, {"target_path": str(file)})[1])
    config = config or _settings.composed(config_path)
    paths = _weights_paths(config, config_path, weights_dir, overrides)
    for key, path in paths.items():
        quoted = str if re.fullmatch(r"[\w/.-]+", path, re.ASCII) else _inputs.render
        argv.append(f"++{key}={quoted(path)}")
    if own := [f"{key}={value}" for key, value in _checkpoint_settings(config, overrides).items()]:
        _report.emit(f"{_report.PREFIX} NOTE this run loads its weights with your {' and '.join(own)}.")
    argv += [str(t) for t in overrides]
    return argv


@contextlib.contextmanager
def _assets_in(cwd: str):
    """Link upstream's assets folder into `cwd`, since its targets use ./assets paths."""
    link = Path(cwd, "assets")
    with contextlib.ExitStack() as cleanup:
        with contextlib.suppress(OSError):  # Skip if `assets` already exists or symlinks are unsupported.
            link.symlink_to(Path(stack.upstream_home(), "assets"))
            cleanup.callback(link.unlink, missing_ok=True)
        yield


def _launch(
    route: str, item: Optional[str], run_name: Optional[str], argv: List[str], env: dict, cwd: str, log_path: str
) -> dict:
    """Run the child, relay its output to stderr and `log_path`, and return its record."""

    def on_line(ln: str):
        sys.stderr.write(ln)
        sys.stderr.flush()

    t_launch = time.time()
    try:
        with _assets_in(cwd) if item is None else contextlib.nullcontext():
            r = core_process.run_logged(
                argv, timeout_s=None, on_line=on_line, log_path=log_path, what=item or "run", env=env, cwd=cwd
            )
        rc, err = r.rc, None
    except OSError as e:
        rc, err = core_process.RC_LAUNCH, f"could not launch: {e}"
    t_exit = time.time()
    _report.emit_status(_report.invocation_line(route, item, run_name, cwd, t_launch, t_exit, rc, argv))
    rec = {
        "name": item,
        "run_name": run_name,
        "route": route,
        "argv": argv,
        "command_line": _report.shell(argv),
        "cwd": cwd,
        "t_launch": round(t_launch, 3),
        "t_exit": round(t_exit, 3),
        "wall_s": round(t_exit - t_launch, 3),
        "rc": rc,
        "log": log_path,
    }
    if err:
        rec["error"] = err
    if rc != 0 and _log_has(log_path, OOM_MARKERS):
        rec["oom"] = True
    return rec


def effective_names(item: Optional[str], overrides: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    """Return (item, run_name) as upstream will read them from the overrides."""
    eff_item = _settings.last_value(overrides, _settings.TASK_KEY)
    eff_run = _settings.last_value(overrides, _settings.RUN_NAME_KEY)
    return (eff_item if eff_item is not None else item), (
        eff_run if eff_run is not None else _settings.SHIPPED_RUN_NAME
    )


def run(*, mode: str, out_dir: str, input_path: Optional[str] = None, overrides: Sequence[str] = ()) -> dict:
    """Run one generation in mode `off` and return the run record."""
    t0 = time.time()
    route = modes.route_of(mode)
    values = _settings.values_of(overrides)
    item, entry = _inputs.load_entry(input_path) if input_path is not None else (None, None)
    out_dir = _inputs.absolute(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    rep = stack.stock_report(mode)
    _report.emit(_report.refused(f"mode {mode} runs the original Proteina-Complexa, without speedups", mode))
    w = stack.weights_gate()
    _report.emit(w["line"])
    if not w["pinned"]:
        _report.emit(_report.bad_weights(w, mode))
        return {"exit_code": _report.EXIT_NOT_ACTIVE, "reason": "weights"}
    cs = stack.console_script()
    cfg_path = stack.pipeline_config()
    config = _settings.composed(cfg_path, item, overrides)
    env, removed = clean_env(cwd=out_dir)
    proof = env_proof(env, cwd=out_dir)
    proof_path = os.path.join(out_dir, PROOF_FILE)
    with open(proof_path, "w", encoding="utf-8") as fh:
        json.dump(dict(proof, removed=removed), fh, indent=1, sort_keys=True)
        fh.write("\n")
    emit = _report.emit_status if proof.get("ok") else _report.emit
    emit(env_clean_line(proof, removed))
    if not proof.get("ok"):
        return {"exit_code": _report.EXIT_NOT_ACTIVE, "reason": "not stock", "proof": proof_path}
    note_ignored(removed)
    argv = compose(
        console_script=cs["path"],
        config_path=cfg_path,
        weights_dir=w["dir"],
        item=item,
        entry=entry,
        overrides=overrides,
        config=config,
        cwd=out_dir,
    )
    eff_item, eff_run, root, before = prelaunch(out_dir, item, overrides, values, config)
    inv = _launch(route, item, eff_run, argv, env, out_dir, os.path.join(out_dir, DESIGN_LOG))
    return finish(
        mode=mode,
        route=route,
        rep=rep,
        t0=t0,
        out_dir=out_dir,
        argv=argv,
        inv=inv,
        values=values,
        item=item,
        eff_item=eff_item,
        eff_run=eff_run,
        root=root,
        before=before,
        entry=entry,
        input_path=input_path,
        overrides=overrides,
        w=w,
        cs=cs,
        cfg_path=cfg_path,
        config=config,
        env_block={"path": proof_path, "ok": proof["ok"], "removed": removed},
    )


def prelaunch(out_dir: str, item: Optional[str], overrides: Sequence[str], values: dict, config=None):
    """Return (item, run_name, root, preexisting designs) and log pre-launch notes."""
    overrides = [*_settings.configured(config), *overrides]
    values.update(_settings.values_of(overrides), seed_given=values["seed_given"], batch_given=values["batch_given"])
    eff_item, eff_run = effective_names(item, overrides)
    root = _outputs.run_root(out_dir, eff_item, eff_run)
    if (root_path := _settings.last_value(overrides, "root_path")) not in (None, "null"):
        # The seed applies only when root_path is not set.
        root, values["seed"] = os.path.join(out_dir, root_path), None
    if not values["counted"]:
        _report.emit(
            f"{_report.PREFIX} NOTE can't tell how many designs to expect, because "
            f"{_settings.NSAMPLES_KEY}={values['nsamples']} and {_settings.NREPEAT_KEY}={values['nrepeat']} aren't "
            "both integers. The run will count as complete if it writes at least one design."
        )
    csv_path = _outputs.results_csv(out_dir)
    if os.path.exists(csv_path):
        _report.emit(
            f"{_report.PREFIX} NOTE {csv_path} already exists, so Proteina-Complexa will skip generation. To generate "
            "new designs, use another --out."
        )
    before = _outputs.design_times(root)
    if before:
        _report.emit(
            f"{_report.PREFIX} WARNING: {root} already contains designs. Any designs and reward tables with the "
            "same names will be overwritten. To keep them, stop now and use another --out or a new ++run_name=NAME"
        )
    return eff_item, eff_run, root, before


def _print_result(inv: dict, census: dict) -> None:
    """Report where the designs are, and whether the run failed or wrote too few."""
    written, logs = census["designs_written"], f"See {DESIGN_LOG} and logs/ in {inv['cwd']}"
    if written:
        _report.emit(f"{_report.PREFIX} Wrote {written} design(s) to {census['root']}")
    if inv["rc"] != 0:
        why = inv.get("error") or f"exit code {inv['rc']}"
        advice = (
            f" The log shows an out-of-memory error, so try a smaller ++{_settings.BATCH_KEY}."
            if inv.get("oom")
            else ""
        )
        _report.emit(f"{_report.PREFIX} ERROR: 'complexa generate' failed ({why}).{advice} {logs}")
    elif census["incomplete"]:
        _report.emit(
            f"{_report.PREFIX} ERROR: expected at least {census['designs_expected'] or 1} new design(s) in "
            f"{census['root']}, but found {written}. {logs}"
        )


def wrappers_ran(kit_record: dict) -> bool:
    """Return whether the run went through the kit's model wrappers, which guard its results."""
    return bool(kit_record["predict_steps"] and kit_record["forwards"])


def finish(
    *,
    mode: str,
    route: str,
    rep: dict,
    t0: float,
    out_dir: str,
    argv: List[str],
    inv: dict,
    values: dict,
    item,
    eff_item,
    eff_run,
    root: str,
    before: dict,
    entry,
    input_path,
    overrides,
    w: dict,
    cs: dict,
    cfg_path: str,
    config,
    env_block: dict,
    kit_record: Optional[dict] = None,
) -> dict:
    """Count the child's designs, write the manifest and report the exit status."""
    root_source = "composed"
    # Fall back to the newest run root if the expected one is unknown or missing.
    if eff_item is None or not os.path.isdir(root):
        found = _outputs.newest_root(out_dir, inv["t_launch"])
        if found is not None and os.path.realpath(found) != os.path.realpath(root):
            root, root_source, before = found, "newest", {}
    jobs, job = _settings.jobs_of(overrides, cfg_path)
    expected = _settings.designs_of(values, jobs, job)
    now = _outputs.design_times(root) if before and expected != 0 else {}  # A job with nothing to do replaces nothing.
    replaced = {path for path in before.keys() & now.keys() if before[path] != now[path]}
    census = _outputs.census(out_dir, root, eff_item, expected, before.keys() - replaced, root_source)
    if (
        values["designs"]
        and census["designs_written"] == inv["rc"] == 0
        and job in range(1, jobs)
        and _log_has(inv["log"], [f"Job id {job} get 0 samples"])
    ):
        _report.emit(
            f"{_report.PREFIX} NOTE job {job} had nothing to do, because all designs were assigned to lower-numbered "
            "jobs. This is not an error."
        )
        census.update(items_complete=True, n_items_complete=1, item_failed={}, incomplete=None)
        rep = {**rep, "partial": []}
    _print_result(inv, census)
    if inv["rc"] == 0 and census["items_complete"] and kit_record and kit_record["rewards_failed"]:
        why = f"failed rewards {kit_record['rewards_failed']}"
        _report.emit(
            f"{_report.PREFIX} WARNING: the designs were written, but {kit_record['rewards_failed']} reward "
            "calculation(s) failed, so the ranking may be wrong. See the warnings in the log, and rewards_*.csv."
            + " Exiting with code 1."
            * (mode != modes.EXACT)
        )
        if mode != modes.EXACT:
            census.update(
                items_complete=False, n_items_complete=0, item_failed={eff_item or "none": why}, incomplete=why
            )
    if replaced:
        # Fail if too few designs are new, so that a loop over seeds can't keep replacing its designs unnoticed.
        fail = census["items_complete"] and census["designs_written"] - len(replaced) < (expected or 1)
        why = f"replaced {len(replaced)} earlier design(s)"
        _report.emit(
            f"{_report.PREFIX} WARNING: this run {why}. To avoid that, give each run its own --out or ++run_name."
            + " Exiting with code 1." * fail
        )
        if fail:
            census.update(
                items_complete=False, n_items_complete=0, item_failed={eff_item or "none": why}, incomplete=why
            )
    for it, why in list(census["item_failed"].items()):
        if inv["rc"] != 0:
            census["item_failed"][it] = (
                f"{why} (rc={inv['rc']}{', oom' if inv.get('oom') else ''}"
                f"{', ' + inv['error'] if inv.get('error') else ''})"
            )
    _report.emit_status(
        _report.outputs_line(
            route, eff_item, census["designs_written"], census["designs_expected"], census["root"], root_source
        )
    )
    rc = 0 if inv["rc"] == 0 else 1
    # Upstream's launcher prints this when the kit fails to activate.
    if rc and _log_has(inv["log"], ["failed with exit code 3\n"]):
        rc = core_report.EXIT_NOT_ACTIVE
    # Tolerate unused optimizations if the kit's wrappers ran, but not missing or unfinished kit_records/ files.
    only_unused = bool(rep.get("partial")) and set(rep["partial"]) <= set(rep["levers"]) and wrappers_ran(kit_record)
    v = core_report.verdict(rc, rep, allow_partial=only_unused, incomplete=census["incomplete"])
    kit = {
        "route": route,
        "route_words": modes.ROUTE_WORDS[route],
        "designs": values["designs"],
        "nsamples": values["nsamples"],
        "nrepeat": values["nrepeat"],
        "seed": values["seed"],
        "seed_source": ("override" if values["seed_given"] else "config (search_binder_local_pipeline.yaml seed)"),
        "seed_of_config": _settings.SHIPPED_SEED if values["seed_given"] else values["seed"],
        "batch": values["batch"],
        "batch_source": (
            "override" if values["batch_given"] else "config (binder_generate.yaml dataloader.batch_size)"
        ),
        "overrides": [str(t) for t in overrides],
        "item": eff_item,
        "run_name": eff_run,
        "entry": entry,
        "input": (_inputs.absolute(input_path) if input_path else None),
        "binder_length": (_inputs.binder_length(entry) if entry else None),
        "designs_written": census["designs_written"],
        "designs_expected": census["designs_expected"],
        "designs_preexisting": census["designs_preexisting"],
        "design_files": census["files"],
        "run_root": census["root"],
        "run_root_source": root_source,
        "weights": {
            "dir": w["dir"],
            "files": list(w["files"]),
            "checked": "sizes",
            "loaded": _checkpoint_settings(config or _settings.composed(cfg_path), argv),
        },
        "console_script": cs,
        "pipeline_config": cfg_path,
        "env_proof": env_block,
        "invocation": inv,
        "wall_s": round(time.time() - t0, 3),
    }
    if kit_record is not None:
        kit["kit_record"] = kit_record
    doc = _manifest.build(
        mode=mode,
        route=route,
        report=rep,
        command=argv,
        stack_block=core_manifest.stack_block(gpu=stack.gpu(), stack_key=stack.stack_key()),
        exit_=v,
        census=census,
        kit=kit,
    )
    mpath = _manifest.write(out_dir, doc)
    _report.emit_status(_manifest.line(mpath))
    if v["partial"] and not rc and v["exit_code"] == core_report.EXIT_NOT_ACTIVE:
        _report.emit(
            _report.refused(
                "the designs were written, but the kit couldn't confirm that all of this mode's optimizations ran "
                f"({', '.join(v['partial'])}). See {mpath}",
                mode,
            )
        )
    _report.emit_status(
        _report.exit_line(
            mode=mode,
            route=route,
            rc=inv["rc"],
            written=census["designs_written"],
            expected=census["designs_expected"],
            wall=time.time() - t0,
            incomplete=census["incomplete"],
            exit_code=v["exit_code"],
            partial=v["partial"],
            gated=v["gated"],
        )
    )
    return {
        "exit_code": v["exit_code"],
        "rc": inv["rc"],
        "census": census,
        "manifest": mpath,
        "invocation": inv,
        "proof": env_block.get("path"),
        "out": out_dir,
    }
