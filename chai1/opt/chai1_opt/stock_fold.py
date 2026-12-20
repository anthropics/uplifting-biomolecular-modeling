"""Run upstream Chai-1 inference for mode `off`, with no optimizations applied.

Usage:
    python -s -m chai1_opt.stock_fold --plan <json> --out_dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

T0 = time.time()
FORBIDDEN_PREFIXES = ("CHAI1_OPT",)
FORBIDDEN_EXACT = ("CHAI_DETERMINISTIC", "CHAI_JIT_PROFILING_OFF", "CUBLAS_WORKSPACE_CONFIG")
ALLOWED_CHAI = ("CHAI_DOWNLOADS_DIR",)
KIT_MODULES = ("chai_proto", "chai_worker")
KIT_DIR_MARK = os.path.join("forward", "fast_inference")


def env_proof(environ=None, path=None, modules=None) -> dict:
    """Raise RuntimeError if forbidden environment variables, kit modules or kit paths are present.

    Call before importing torch.
    """
    environ = os.environ if environ is None else environ
    path = sys.path if path is None else path
    modules = sys.modules if modules is None else modules
    bad_env = sorted(
        k
        for k in environ
        if k.startswith(FORBIDDEN_PREFIXES) or k in FORBIDDEN_EXACT or (k.startswith("CHAI_") and k not in ALLOWED_CHAI)
    )
    bad_mod = sorted(m for m in modules if m.split(".")[0] in KIT_MODULES)
    bad_path = sorted(p for p in path if KIT_DIR_MARK in os.path.normpath(p))
    proof = {
        "schema": "chai1_opt.stock_env_proof/1",
        "clean": not (bad_env or bad_mod or bad_path),
        "forbidden_env_present": bad_env,
        "kit_modules_loaded": bad_mod,
        "kit_dirs_on_path": bad_path,
        "torch_imported_before_proof": "torch" in modules,
        "chai_lab_imported_before_proof": "chai_lab" in modules,
        "CHAI_DOWNLOADS_DIR": environ.get("CHAI_DOWNLOADS_DIR"),
        "python": sys.version.split()[0],
        "argv": list(sys.argv),
    }
    proof["core"] = _core_proof(environ, path, modules)
    if proof["core"] is not None and not proof["core"]["ok"]:
        proof["clean"] = False
    if not proof["clean"]:
        core_why = (proof["core"] or {}).get("violations")
        raise RuntimeError(
            f"environment for the original Chai-1 code is not clean: env={bad_env} modules={bad_mod} path={bad_path}"
            + (f" core={core_why}" if core_why else "")
        )
    return proof


def _core_proof(environ, path, modules):
    """Run opt_core's clean-process check, or return ok if opt_core can't be imported."""
    try:
        from . import _core

        _core.ensure_importable()
        from opt_core import stock_proof as _sp
    except Exception as e:  # noqa: BLE001
        return {"ok": True, "unavailable": repr(e), "violations": None, "proof": None}
    kit_dirs = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "forward")]
    p = _sp.env_proof(
        env_absent=list(FORBIDDEN_PREFIXES) + list(FORBIDDEN_EXACT),
        kit_dirs=[os.path.normpath(d) for d in kit_dirs],
        module_prefixes=list(KIT_MODULES),
        environ=environ,
        modules=modules,
        path=list(path),
    )
    return {"ok": bool(p["ok"]), "violations": None if p["ok"] else _sp.violations_sentence(p), "proof": p}


def clean_environment(environ=None) -> dict:
    environ = dict(os.environ if environ is None else environ)
    for k in list(environ):
        if (
            k.startswith(FORBIDDEN_PREFIXES)
            or k in FORBIDDEN_EXACT
            or (k.startswith("CHAI_") and k not in ALLOWED_CHAI)
        ):
            environ.pop(k)
    return environ


def lookup_sequences(fasta: str):
    """Return each input entity's sequence as chai-lab parses it, for MSA lookup."""
    from pathlib import Path
    from chai_lab.data.dataset.inference_dataset import raw_inputs_to_entitites_data, read_inputs

    return [entity.sequence for entity in raw_inputs_to_entitites_data(read_inputs(Path(fasta)))]


def has_protein(fasta: str) -> bool:
    with open(fasta) as file:
        return ">protein" in file.read().lower().replace(" ", "")


def msa_directory_for(fasta: str, msa_dir):
    """Return the msa_directory for run_inference, the MSA files found and the chain count.

    The directory is None for `msa_empty`, the placeholder that `pred` uses for no MSA directory.
    """
    from pathlib import Path

    seqs = lookup_sequences(fasta)
    if not msa_dir:
        return None, [], len(seqs)
    from chai_lab.data.parsing.msas.aligned_pqt import expected_basename

    present = sorted({expected_basename(q) for q in seqs if (Path(msa_dir) / expected_basename(q)).is_file()})
    if not present and Path(msa_dir).name == "msa_empty":
        return None, [], len(seqs)
    if not present and has_protein(fasta):
        sys.stderr.write(
            f"[chai1-opt] WARNING: {Path(fasta).stem} is predicted without an MSA, because no .aligned.pqt file in "
            f"{msa_dir} matches any of its sequences exactly.\n"
        )
    return Path(msa_dir), present, len(seqs)


def pqt_rows(path) -> int:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        import pandas as pd

        return int(len(pd.read_parquet(path)))
    return int(pq.ParquetFile(path).metadata.num_rows)


def msa_depths(fasta: str, msa_dir):
    """Return (n_chains, MSA row counts per chain), with 0 for chains without an MSA."""
    from pathlib import Path

    seqs = lookup_sequences(fasta)
    if not msa_dir:
        return len(seqs), [0] * len(seqs)
    from chai_lab.data.parsing.msas.aligned_pqt import expected_basename

    depths = []
    for q in seqs:
        p = Path(msa_dir) / expected_basename(q)
        depths.append(pqt_rows(p) if p.is_file() else 0)
    return len(seqs), depths


def defaults_check(fold: dict, run_inference) -> dict:
    """Compare fold keywords with run_inference's signature defaults."""
    import inspect

    params = inspect.signature(run_inference).parameters
    out = {"checked": 0, "mismatch": {}, "not_in_signature": []}
    for k, v in fold.items():
        if k not in params or params[k].default is inspect.Parameter.empty:
            out["not_in_signature"].append(k)
            continue
        out["checked"] += 1
        if params[k].default != v:
            out["mismatch"][k] = {"passed": v, "default": params[k].default}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -s -m chai1_opt.stock_fold")
    ap.add_argument("--plan", required=True, help="Path or descriptor of a JSON file listing every input of this run.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", default="off")
    a = ap.parse_args(argv)
    named = not a.plan.isdigit()  # Leave a descriptor open, since it doubles as stdout if pred's was closed.
    plan = json.load(open(a.plan if named else int(a.plan), "r", encoding="utf-8", closefd=named))
    tag_dir = os.path.join(os.path.abspath(a.out_dir), a.tag)
    os.makedirs(tag_dir, exist_ok=True)
    proof = env_proof()  # Check the environment as inherited, before importing torch.
    proof["det"] = int(plan.get("det", 0))
    proof["run_kwargs"] = dict(plan["fold"])
    proof["settings_non_default"] = dict(plan.get("non_default") or {})
    from . import det as _det, outputs as _out, report as _rep

    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(
            f"{_rep.STOCK_PREFIX} ENV-CLEAN ok: env={len(os.environ)} forbidden=none kit_modules=none kit_dirs=none "
            f"torch_before_proof={proof['torch_imported_before_proof']} det={proof['det']}\n"
        )
    sys.stderr.flush()
    lv = _det.level(plan.get("det", 0))
    for k, v in _det.env_before_torch(lv).items():
        os.environ[k] = v
    import torch  # noqa: F401

    det_state = _det.apply(lv, torch)
    from pathlib import Path
    import chai_lab
    from chai_lab.chai1 import run_inference
    import chai_lab.chai1 as _chai1_mod
    from . import _servers, forward_timer as _ft

    _servers.gate()
    asked_mode = plan.get("asked_mode", "off")
    with_fixes = asked_mode in ("fast", "big")
    if asked_mode != "off":  # Keep the checks and fixes of the mode that this run replaces.
        from . import letters, pitfalls

        pitfalls.watch(_chai1_mod)
        letters.mend(asked_mode)
        _chai1_mod.plot_msa = pitfalls.checked_plot(_chai1_mod.plot_msa)
        _chai1_mod.save_to_cif = pitfalls.checked_save(_chai1_mod.save_to_cif)
    _ft.install(_chai1_mod, _rep.STOCK_PREFIX)  # Wrap run_folding_on_context to time it and reset peak memory stats.
    fold = dict(plan["fold"])
    proof.update(
        det_applied=det_state,
        chai_lab_version=getattr(chai_lab, "__version__", None),
        torch_version=torch.__version__,
        defaults_check=defaults_check(fold, run_inference),
    )
    dc = proof["defaults_check"]
    expected = dict(plan.get("non_default") or {})  # Flags the user set to non-default values.
    got = {k: m["passed"] for k, m in dc["mismatch"].items()}
    if got != expected or dc["not_in_signature"]:  # Settings the user didn't change must match upstream's defaults.
        expected, dc = _rep.without_login(expected), _rep.without_login(dc)
        sys.stderr.write(
            f"{_rep.STOCK_PREFIX} ERROR: the run_inference arguments in the plan do not match the installed chai_lab "
            f"defaults plus the given flags {expected}: {dc}\n"
        )
        sys.stderr.flush()
        return 2
    pass_kw = dict(fold, device=plan.get("device") or "cuda:0")  # Upstream resolves device=None to cuda:0.
    # run_inference expects Path objects for these.
    pass_kw.update({k: Path(pass_kw[k]) for k in ("constraint_path", "template_hits_path") if pass_kw.get(k)})
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(_rep.settings_line(_rep.STOCK_PREFIX, pass_kw) + "\n")
    sys.stderr.flush()
    _rep.print_ready("stock", T0, prefix=_rep.STOCK_PREFIX)
    msa_dir = plan.get("msa_dir")
    rows = []
    for item in plan["items"]:
        key = item["key"]
        if (lv or with_fixes) and item["seeds"]:
            # Seed here because chai-lab draws random rotations before it sets the seed.
            torch.manual_seed(item["seeds"][0] % 2**64)
        try:
            msa_directory, present, n_chains = msa_directory_for(item["fasta"], msa_dir)
            if with_fixes and not present and not has_protein(item["fasta"]):
                msa_directory = None
            depth_chains, depths = msa_depths(item["fasta"], msa_dir)
            item_error = None
        except Exception as e:  # noqa: BLE001  # Unreadable inputs fail only this item, not the whole pass.
            msa_directory, present, n_chains, depth_chains, depths, item_error = None, [], None, 0, [], f"inputs: {e!r}"
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(
                f"{_rep.STOCK_PREFIX} MSA form={'directory' if msa_directory else 'none'} item={key} "
                f"aligned_pqt={len(present)}/{n_chains} msa_dir={msa_dir or 'none'}\n"
            )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(_rep.msa_depth_line(_rep.STOCK_PREFIX, key, depth_chains, depths, msa_dir) + "\n")
        sys.stderr.flush()
        for s in item["seeds"] or [None]:  # Without seeds, make one unseeded call, as upstream does.
            od = Path(tag_dir) / key / ("seed_none" if s is None else f"seed_{s}")
            row = {
                "key": key,
                "id": item.get("id"),
                "seed": (None if s is None else int(s)),
                "tag": a.tag,
                "settings": plan.get("non_default") or {},
                "det": det_state,
                "msa_form": "directory" if msa_directory else "none",
                "msa_dir": msa_dir,
                "aligned_pqt_present": present,
                "n_chains": n_chains,
                "status": "fail",
                "t_start": time.time(),
            }
            t0 = time.perf_counter()
            try:
                if item_error is not None:
                    raise RuntimeError(item_error)
                if od.exists() and any(od.iterdir()):
                    raise RuntimeError(f"{od} exists and is not empty (Chai-1 requires an empty output directory)")
                od.mkdir(parents=True, exist_ok=True)
                cand = run_inference(
                    fasta_file=Path(item["fasta"]),
                    output_dir=od,
                    msa_directory=msa_directory,
                    seed=(None if s is None else int(s)),
                    **pass_kw,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                row["wall_s"] = time.perf_counter() - t0
                row["forward"] = _ft.last(1)
                row["forward_s"] = row["forward"][0]["forward_s"] if row["forward"] else None
                row["n_samples"] = _out.n_samples(cand)
                row["files"] = sorted(os.listdir(od))
                row["status"] = "ok"
            except Exception as e:  # noqa: BLE001
                row["wall_s"] = time.perf_counter() - t0
                row["error"] = (repr(e) + " | " + traceback.format_exc()[-1500:])[:2000]
                sys.stderr.write(f"{_rep.STOCK_PREFIX} SEED FAIL {key} {'none' if s is None else s} {row['error']}\n")
            peak = _ft.read_peak()
            row["max_mem_alloc_gb"] = round(peak["alloc_gib"], 2) if peak is not None else None
            rows.append(row)
            if row["status"] != "ok" or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(
                    f"{_rep.STOCK_PREFIX} SEED {key} {'none' if s is None else s} {row['status']} "
                    f"wall={row['wall_s']:.1f}s\n"
                )
            else:
                sys.stderr.write(
                    f"{_rep.PREFIX} Predicted {key}{'' if s is None else f' (seed {s})'} in {row['wall_s']:.1f} s.\n"
                )
            sys.stderr.flush()
    n_ok = sum(r["status"] == "ok" for r in rows)
    if asked_mode != "off" and (failed := list(dict.fromkeys(r["key"] for r in rows if r["status"] != "ok"))):
        names = ", ".join(failed[:5]) + (f" and {len(failed) - 5} more" if failed[5:] else "")
        sys.stderr.write(f"{_rep.PREFIX} ERROR: predictions failed for {names}. See the SEED FAIL lines above.\n")
    elif n_ok != len(rows) or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(f"{_rep.STOCK_PREFIX} DONE {n_ok}/{len(rows)} seed-folds ok wall={time.time() - T0:.1f}s\n")
    else:
        sys.stderr.write(f"{_rep.STOCK_PREFIX} Results are in {tag_dir}\n")
    return 0 if n_ok == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
