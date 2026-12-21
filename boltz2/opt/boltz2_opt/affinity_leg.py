"""Run upstream's affinity pass, copied verbatim, on one input in a clean interpreter.

In seeded runs, the caller passes in the RNG states left by the structure pass, so the affinity
model continues the same random streams as upstream's single process. Only the standard library is
imported at module level.

Usage:
    python -s -m boltz2_opt.affinity_leg <request.json> | --serve
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
from typing import List, Optional

# Affinity options follow boltz main.py predict's click defaults.
DEFAULTS = {
    "sampling_steps_affinity": 200,
    "diffusion_samples_affinity": 5,
    "affinity_mw_correction": False,
    "affinity_checkpoint": None,
}
# Default checkpoint name, as in main.py: `affinity_checkpoint = cache / "boltz2_aff.ckpt"`.
AFFINITY_CKPT = "boltz2_aff.ckpt"
REQUEST, RNG = "request.json", "rng.pkl"
TP_FORM = "rank0_only"
TP_WHAT = "affinity"
NOT_TAKEN = "affinity_result_not_taken"
_CALLS = {TP_WHAT: 0}
# `process` reuses one interpreter for all requests, `item` starts one per request.
FORM_ENV, FORMS = "BOLTZ_AFFINITY_LEG", ("process", "item")
SERVE_FLAG = "--serve"
RESULT = "[boltz2-opt affinity] RESULT"
_SERVER = {"proc": None, "python": None, "starts": 0, "requests": 0}
_MEMO = {"installed": False, "entries": {}, "builds": 0, "hits": 0, "disabled": None}


def request(
    *,
    out_dir,
    targets_dir,
    msa_dir,
    constraints_dir,
    template_dir,
    extra_mols_dir,
    cache,
    mol_dir,
    num_workers: int,
    diffusion_process_args: dict,
    pairformer_args: dict,
    msa_args: dict,
    **overrides,
) -> dict:
    """Build the JSON-serializable request for one affinity run."""
    s = lambda p: None if p is None else os.fspath(p)  # noqa: E731
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown affinity option(s) {sorted(unknown)}, expected one of {sorted(DEFAULTS)}")
    return {
        "out_dir": s(out_dir),
        "targets_dir": s(targets_dir),
        "msa_dir": s(msa_dir),
        "constraints_dir": s(constraints_dir),
        "template_dir": s(template_dir),
        "extra_mols_dir": s(extra_mols_dir),
        "cache": s(cache),
        "mol_dir": s(mol_dir),
        "num_workers": int(num_workers),
        "diffusion_process_args": dict(diffusion_process_args),
        "pairformer_args": dict(pairformer_args),
        "msa_args": dict(msa_args),
        **DEFAULTS,
        **overrides,
    }


def write_request(leg_dir, req: dict, rng: dict) -> str:
    os.makedirs(leg_dir, exist_ok=True)
    rng_path = os.path.join(os.fspath(leg_dir), RNG)
    with open(rng_path, "wb") as f:
        pickle.dump(rng, f, protocol=pickle.HIGHEST_PROTOCOL)
    path = os.path.join(os.fspath(leg_dir), REQUEST)
    with open(path, "w") as f:
        json.dump(dict(req, rng=rng_path), f, indent=1)
    return path


def command(request_path: str, python: Optional[str] = None) -> List[str]:
    return [python or sys.executable, "-s", "-m", "boltz2_opt.affinity_leg", os.fspath(request_path)]


def leg_form(environ=None) -> str:
    env = os.environ if environ is None else environ
    w = (env.get(FORM_ENV) or "").strip().lower()
    return w if w in FORMS else "process"


def server_command(python: Optional[str] = None) -> List[str]:
    return [python or sys.executable, "-s", "-m", "boltz2_opt.affinity_leg", SERVE_FLAG]


def _server(python: Optional[str] = None):
    import atexit
    import subprocess

    p = _SERVER["proc"]
    if p is not None and p.poll() is None:
        return p
    p = subprocess.Popen(
        server_command(python or _SERVER["python"]), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    if _SERVER["starts"] == 0:
        atexit.register(close_server)
    _SERVER.update(proc=p, python=python or _SERVER["python"], starts=_SERVER["starts"] + 1)
    sys.stderr.write(
        f"[boltz2-opt affinity] started the affinity server process (pid {p.pid}, start #{_SERVER['starts']})\n"
    )
    sys.stderr.flush()
    return p


def warm(python: Optional[str] = None) -> bool:
    if leg_form() != "process":
        return False
    try:
        _server(python)
        return True
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(
            f"[boltz2-opt affinity] failed to start the affinity server process early ({type(e).__name__}: {e}). It "
            "will be started for the first affinity prediction.\n"
        )
        return False


def close_server(timeout: float = 120.0) -> Optional[int]:
    p = _SERVER.get("proc")
    if p is None:
        return None
    _SERVER["proc"] = None
    try:
        if p.stdin and not p.stdin.closed:
            p.stdin.close()
        try:
            return p.wait(timeout=timeout)
        except Exception:  # noqa: BLE001
            p.terminate()
            sys.stderr.write(
                f"[boltz2-opt affinity] affinity server process (pid {p.pid}) did not finish within {timeout:.0f} s "
                "and was terminated at exit\n"
            )
            return p.wait(timeout=30)
    except Exception:  # noqa: BLE001
        return None


def serve_request(request_path: str, python: Optional[str] = None) -> int:
    """Run a request in the shared interpreter and return its exit code."""
    import subprocess

    path = os.fspath(request_path)
    for attempt in (1, 2):
        try:
            p = _server(python)
            p.stdin.write(path + "\n")
            p.stdin.flush()
            break
        except Exception as e:  # noqa: BLE001
            _SERVER["proc"] = None
            if attempt == 2:
                sys.stderr.write(
                    f"[boltz2-opt affinity] affinity server process unavailable ({type(e).__name__}: {e}). Falling "
                    "back to a separate process for this prediction.\n"
                )
                sys.stderr.flush()
                return int(subprocess.run(command(path, python)).returncode)
    _SERVER["requests"] += 1
    for line in iter(p.stdout.readline, ""):
        if f"{RESULT} rc=" in line:  # RESULT may follow an unfinished progress bar.
            return int(line.partition(f"{RESULT} rc=")[2].split()[0])
        sys.stdout.write(line)
        sys.stdout.flush()
    # The server exited before reporting this request's result.
    rc = p.wait()
    _SERVER["proc"] = None
    sys.stderr.write(
        f"[boltz2-opt affinity] affinity server process (pid {p.pid}) exited with code {rc} while running {path}. "
        "This affinity prediction failed.\n"
    )
    sys.stderr.flush()
    return int(rc) if rc else 1


def run_leg(request_path: str, python: Optional[str] = None) -> int:
    import subprocess

    if leg_form() == "item":
        return int(subprocess.run(command(request_path, python)).returncode)
    return serve_request(request_path, python)


def tp_word() -> str:
    return f"affinity_leg={TP_FORM}"


def _prefix() -> str:
    from . import report  # Imported here because report imports this module.

    return report.PREFIX


def _leg_key() -> str:
    _CALLS[TP_WHAT] += 1
    return f"{TP_WHAT}/{_CALLS[TP_WHAT]}"


NO_RESULT = "the affinity prediction produced no result (see the worker log)"


def failure(rc: int, result) -> Optional[str]:
    if rc != 0 or not result.is_file():
        return NO_RESULT
    return (
        None if all(map(math.isfinite, json.loads(result.read_text()).values())) else "the affinity is NaN or infinite"
    )


def make_room() -> None:
    torch = sys.modules.get("torch")
    if torch and torch.cuda.is_initialized() and torch.cuda.mem_get_info()[0] < 16 << 30:
        torch.cuda.empty_cache()


def _leg_files(out_dir: str) -> List[str]:
    """List affinity result files under `out_dir`, as written by main.py's BoltzAffinityWriter."""
    import glob

    root = os.fspath(out_dir)
    return sorted(
        os.path.relpath(p, root) for p in glob.glob(os.path.join(glob.escape(root), "predictions", "*", "affinity_*"))
    )


def _take_files(own_out_dir: str, rank0_out_dir: str, files: List[str]) -> List[str]:
    import shutil

    if os.path.realpath(os.fspath(own_out_dir)) == os.path.realpath(os.fspath(rank0_out_dir)):
        return []
    made = []
    for rel in files:
        src, dst = os.path.join(os.fspath(rank0_out_dir), rel), os.path.join(os.fspath(own_out_dir), rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.lexists(dst):
            os.unlink(dst)
        shutil.copyfile(src, dst)
        made.append(dst)
    return made


def execute(request_path: str, python: Optional[str] = None) -> int:
    """Run an affinity request and return its exit code.

    With several GPUs, only rank 0 runs it, and the other ranks copy its result files.
    """
    import subprocess
    from opt_core.mem.rowpair import launch

    make_room()
    if int(launch.world_size()) <= 1:
        return run_leg(request_path, python)
    from opt_core.mem.rowpair import RowpairRefused, dist as D, rankdata as RD

    if not D.is_dist():
        raise RowpairRefused(
            f"rank {launch.rank()} of {launch.world_size()} has no process group for the affinity "
            f"prediction ({tp_word()})",
            lever="n_gpu",
        )
    cm = D.comm()
    req = json.load(open(request_path))
    key = _leg_key()  # Advance the counter on every rank so that the keys match.
    if int(cm.rank) == 0:
        try:
            rc = int(run_leg(request_path, python))
            files = _leg_files(req["out_dir"]) if rc == 0 else []
        except BaseException as e:  # Broadcast the failure so that every rank raises.
            RD.broadcast_features(None, src=0, key=key, status=RD.status_word(e), what=TP_WHAT, carry_rng=False)
            raise
        got = {"rc": rc, "out_dir": os.fspath(req["out_dir"]), "files": files}
        RD.broadcast_features(got, src=0, key=key, what=TP_WHAT, carry_rng=False)
        word, tail = "ok", ""
    else:
        fb = RD.broadcast_features(None, src=0, key=key, what=TP_WHAT, carry_rng=False)
        got = fb.feats
        try:
            copied = _take_files(req["out_dir"], got["out_dir"], list(got["files"])) if int(got["rc"]) == 0 else []
            word = "ok"
        except BaseException as e:
            copied, word = [], RD.status_word(e)
        tail = f" wait_s={float(fb.wait_s):.1f} copied={len(copied)} from={got['out_dir']}"
    # Every rank must finish copying before the caller moves rank 0's files.
    acks = cm.allgather_obj((int(cm.rank), word))
    print(
        f"{_prefix()} {tp_word()} rank={cm.rank} ranks={cm.world} rc={int(got['rc'])} files={len(got['files'])}{tail}",
        flush=True,
    )
    bad = [(r, w) for r, w in acks if w != "ok"]
    if bad:
        raise RowpairRefused(
            f"{NOT_TAKEN}: rank(s) {[r for r, _ in bad]} of {cm.world} failed to copy the affinity result from rank 0 "
            f"({'; '.join(f'rank {r}: {w}' for r, w in bad)})",
            lever="n_gpu",
        )
    return int(got["rc"])


def reset_for_tests() -> None:
    _CALLS[TP_WHAT] = 0
    close_server(timeout=10)
    _SERVER.update(proc=None, python=None, starts=0, requests=0)
    _MEMO.update(installed=False, entries={}, builds=0, hits=0, disabled=None)


def preamble() -> None:
    """Apply main.py `predict`'s process preamble, except seeding."""
    import warnings
    import torch
    from rdkit import Chem

    warnings.filterwarnings("ignore", ".*that has Tensor Cores. To properly utilize them.*")
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    for key in ["CUEQ_DEFAULT_CONFIG", "CUEQ_DISABLE_AOT_TUNING"]:
        os.environ[key] = os.environ.get(key, "1")


def set_rng(rng: dict) -> None:
    import random
    import numpy as np
    import torch

    torch.set_rng_state(rng["torch"])
    np.random.set_state(rng["np"])
    random.setstate(rng["py"])
    torch.cuda.set_rng_state(rng["cuda"])


def _rng_snapshot():
    import random
    import numpy as np
    import torch

    return torch.get_rng_state().clone(), np.random.get_state(), random.getstate()


def _rng_restore(snap) -> None:
    import random
    import numpy as np
    import torch

    torch.set_rng_state(snap[0])
    np.random.set_state(snap[1])
    random.setstate(snap[2])


def _rng_digest(snap) -> str:
    import hashlib

    h = hashlib.sha256()
    h.update(snap[0].numpy().tobytes())
    h.update(repr((snap[1][0], snap[1][2:])).encode())
    h.update(snap[1][1].tobytes())
    h.update(pickle.dumps(snap[2], protocol=4))
    return h.hexdigest()


def memoize_constructor(cls, name: str = "load_from_checkpoint"):
    """Memoize a model constructor, including its effect on the CPU RNG states."""
    import functools

    cur = cls.__dict__.get(name)
    if getattr(cur, "_boltz2_opt_memo", False):
        return cur
    orig = getattr(cls, name)

    def _key(checkpoint_path, args, kwargs, digest):
        p = os.fspath(checkpoint_path) if isinstance(checkpoint_path, (str, os.PathLike)) else repr(checkpoint_path)
        try:
            st = os.stat(p)
            stamp = f"{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            stamp = "-"
        return json.dumps([p, stamp, repr(args), json.dumps(kwargs, sort_keys=True, default=repr)]), digest

    @functools.wraps(getattr(orig, "__func__", orig))
    def memo(klass, checkpoint_path, *args, **kwargs):
        pre = _rng_snapshot()
        key = _key(checkpoint_path, args, kwargs, _rng_digest(pre))
        ent = None if _MEMO["disabled"] else _MEMO["entries"].get(key)
        if ent is not None:
            _MEMO["hits"] += 1
            _rng_restore(ent["post"])
            print(
                f"[boltz2-opt affinity] reusing the affinity model loaded for request #{ent['built_at']}; memo "
                f"hits={_MEMO['hits']} builds={_MEMO['builds']}",
                flush=True,
            )
            return ent["module"]
        cuda_before = _cuda_rng_state()
        raw = getattr(orig, "__func__", None) or getattr(orig, "__wrapped__", None)
        if klass is not cls and raw is not None:
            module = raw(klass, checkpoint_path, *args, **kwargs)
        else:
            module = orig(checkpoint_path, *args, **kwargs)
        _MEMO["builds"] += 1
        cuda_after = _cuda_rng_state()
        if cuda_before is not None and cuda_after is not None and not bool((cuda_before == cuda_after).all()):
            _MEMO["disabled"] = "constructor_draws_on_the_cuda_generator"
            print(
                "[boltz2-opt affinity] building the affinity model used the CUDA random generator, so "
                "model caching is disabled",
                flush=True,
            )
        elif not _MEMO["disabled"]:
            _MEMO["entries"][key] = {
                "module": module,
                "post": _rng_snapshot(),
                "built_at": _SERVER.get("requests") or _MEMO["builds"],
            }
            for (how, _), other in _MEMO["entries"].items():
                # Entries differing only in RNG state have identical weights, so they share one module.
                if how == key[0]:
                    other["module"] = module
        return module

    memo._boltz2_opt_memo = True
    wrapper = classmethod(memo)
    wrapper._boltz2_opt_memo = True
    setattr(cls, name, wrapper)
    _MEMO["installed"] = True
    return wrapper


def _cuda_rng_state():
    try:
        import torch

        return torch.cuda.get_rng_state().clone() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
    except Exception:  # noqa: BLE001
        return None


def _after_request() -> None:
    """Move cached models to the CPU and release cached GPU memory.

    This frees GPU memory for the next structure pass, which runs in another process.
    """
    try:
        import gc
        import torch

        for module in {ent["module"] for ent in _MEMO["entries"].values()}:
            try:
                module.cpu()
            except Exception:  # noqa: BLE001
                pass
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def handle_request(request_path: str) -> int:
    """Handle one request in the server, with the affinity model cached."""
    req = json.load(open(request_path))
    with open(req["rng"], "rb") as f:
        rng = pickle.load(f)
    _SERVER["requests"] = int(_SERVER.get("requests") or 0) + 1
    print(
        f"[boltz2-opt affinity] running the original Boltz affinity prediction for {req['out_dir']} in the affinity "
        f"server process (pid {os.getpid()}, request #{_SERVER['requests']}). Options: "
        f"{json.dumps({k: req[k] for k in DEFAULTS})}",
        flush=True,
    )
    from boltz.model.models.boltz2 import Boltz2

    memoize_constructor(Boltz2)
    set_rng(rng)
    return run(req)


def serve(stdin=None, handle=None) -> int:
    """Read request paths from stdin, run each, and print a RESULT line for it."""
    import traceback

    stdin = sys.stdin if stdin is None else stdin
    handle = handle_request if handle is None else handle
    if handle is handle_request:
        try:
            preamble()
            import pytorch_lightning  # noqa: F401
            import boltz.main  # noqa: F401
            import boltz.model.models.boltz2  # noqa: F401
            import torch

            if torch.cuda.is_available():
                torch.cuda.init()
                torch.empty(1, device="cuda")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        print(f"[boltz2-opt affinity] affinity server process ready (pid {os.getpid()})", flush=True)
    for raw in stdin:
        path = raw.strip()
        if not path:
            continue
        try:
            rc = int(handle(path) or 0)
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            rc = 1
        sys.stderr.flush()
        print(f"{RESULT} rc={rc} request={path}", flush=True)
        if handle is handle_request:
            _after_request()
    return 0


def run(req: dict) -> int:
    """Run upstream's affinity prediction for one request.

    Follows boltz/main.py `predict`, the affinity block after the structure pass, verbatim, except
    that (1) inputs come from the request, (2) model arguments are already dicts, and (3) the
    Trainer is rebuilt. Keep the Trainer's arguments in sync with main.py.
    """
    from dataclasses import asdict
    from pathlib import Path
    import click
    from pytorch_lightning import Trainer
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Manifest
    from boltz.data.write.writer import BoltzAffinityWriter
    from boltz.main import BoltzProcessedInput, BoltzSteeringParams, filter_inputs_affinity
    from boltz.model.models.boltz2 import Boltz2

    P = lambda k: None if req.get(k) is None else Path(req[k])  # noqa: E731
    out_dir, cache, mol_dir = P("out_dir"), P("cache"), P("mol_dir")
    processed = BoltzProcessedInput(
        manifest=Manifest.load(P("targets_dir").with_name("manifest.json")),
        targets_dir=P("targets_dir"),
        msa_dir=P("msa_dir"),
        constraints_dir=P("constraints_dir"),
        template_dir=P("template_dir"),
        extra_mols_dir=P("extra_mols_dir"),
    )
    manifest = processed.manifest
    sampling_steps_affinity, diffusion_samples_affinity = (
        int(req["sampling_steps_affinity"]),
        int(req["diffusion_samples_affinity"]),
    )
    affinity_mw_correction = bool(req["affinity_mw_correction"])
    affinity_checkpoint = None if req.get("affinity_checkpoint") is None else Path(req["affinity_checkpoint"])
    num_workers, override = int(req["num_workers"]), False
    asdict_diffusion_params, asdict_pairformer_args, asdict_msa_args = (
        req["diffusion_process_args"],
        req["pairformer_args"],
        req["msa_args"],
    )

    # Follows boltz/main.py predict(): "Check if affinity predictions are needed" .. the end of the
    # affinity block (verbatim; comments upstream's).
    # Check if affinity predictions are needed
    if any(r.affinity for r in manifest.records):
        # Print header
        click.echo("\nPredicting property: affinity\n")

        # Validate inputs
        manifest_filtered = filter_inputs_affinity(
            manifest=manifest,
            outdir=out_dir,
            override=override,
        )
        if not manifest_filtered.records:
            click.echo("Found existing affinity predictions for all inputs, skipping.")
            return 0

        msg = f"Running affinity prediction for {len(manifest_filtered.records)} input"
        msg += "s." if len(manifest_filtered.records) > 1 else "."
        click.echo(msg)

        pred_writer = BoltzAffinityWriter(
            data_dir=processed.targets_dir,
            output_dir=out_dir / "predictions",
        )

        data_module = Boltz2InferenceDataModule(
            manifest=manifest_filtered,
            target_dir=out_dir / "predictions",
            msa_dir=processed.msa_dir,
            mol_dir=mol_dir,
            num_workers=num_workers,
            constraints_dir=processed.constraints_dir,
            template_dir=processed.template_dir,
            extra_mols_dir=processed.extra_mols_dir,
            override_method="other",
            affinity=True,
        )

        predict_affinity_args = {
            "recycling_steps": 5,
            "sampling_steps": sampling_steps_affinity,
            "diffusion_samples": diffusion_samples_affinity,
            "max_parallel_samples": 1,
            "write_confidence_summary": False,
            "write_full_pae": False,
            "write_full_pde": False,
        }

        # Load affinity model
        if affinity_checkpoint is None:
            affinity_checkpoint = cache / "boltz2_aff.ckpt"

        steering_args = BoltzSteeringParams()
        steering_args.fk_steering = False
        steering_args.physical_guidance_update = False
        steering_args.contact_guidance_update = False

        model_module = Boltz2.load_from_checkpoint(
            affinity_checkpoint,
            strict=True,
            predict_args=predict_affinity_args,
            map_location="cpu",
            diffusion_process_args=asdict_diffusion_params,
            ema=False,
            pairformer_args=asdict_pairformer_args,
            msa_args=asdict_msa_args,
            steering_args=asdict(steering_args),
            affinity_mw_correction=affinity_mw_correction,
        )
        model_module.eval()

        trainer = Trainer(default_root_dir=out_dir, strategy="auto", callbacks=[pred_writer], accelerator="gpu", devices=1, precision="bf16-mixed")   # (3)
        trainer.predict(
            model_module,
            datamodule=data_module,
            return_predictions=False,
        )
    return 0


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == [SERVE_FLAG]:
        return serve()
    if len(argv) != 1:
        sys.stderr.write(
            "usage: python -s -m boltz2_opt.affinity_leg <request.json> | --serve (request paths on stdin)\n"
        )
        return 2
    req = json.load(open(argv[0]))
    with open(req["rng"], "rb") as f:
        rng = pickle.load(f)
    print(
        f"[boltz2-opt affinity] running the original Boltz affinity prediction for {req['out_dir']} in a separate "
        f"process (pid {os.getpid()}). Options: {json.dumps({k: req[k] for k in DEFAULTS})}",
        flush=True,
    )
    preamble()
    set_rng(rng)
    return run(req)


if __name__ == "__main__":
    sys.exit(main())
