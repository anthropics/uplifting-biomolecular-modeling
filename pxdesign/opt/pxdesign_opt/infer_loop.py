"""Run PXDesign inference in-process.

Follows `pxdesign.runner.inference.main()` (`runner/inference.py:207-237`), except that seeding can
be deterministic and downloads are disabled.
"""

import glob
import json
import os
import time
from typing import List, Optional

from . import TAG
from . import det as _det

CKPT_ENV, CCD_ENV = "PXDESIGN_CKPT_DIR", "PROTENIX_DATA_ROOT_DIR"


def _no_download(url, path, **_):
    raise SystemExit(
        f"[{TAG}] File not found: {path}. The design command does not download files. Run `bash run.sh install "
        "--weights DIR` to fetch the official files"
    )


def warn_of_failed_weights(ckpt_dir: Optional[str] = None) -> None:
    from opt_core import weights_folder

    for folder in filter(None, (ckpt_dir or os.environ.get(CKPT_ENV), os.environ.get(CCD_ENV))):
        weights_folder.warn_of_failed(f"[{TAG}]", glob.glob(glob.escape(folder) + "/*"))


def preflight(
    pins: dict, ckpt_dir: Optional[str], out_dir: Optional[str] = None, model_name: Optional[str] = None
) -> dict:
    """Exit if the checkpoint directory or CCD cache lacks a required file.

    Returns a record of the files checked.
    """
    ckpt_dir = ckpt_dir or os.environ.get(CKPT_ENV)
    if not ckpt_dir:
        raise SystemExit(
            f"[{TAG}] {CKPT_ENV} is not set. Set it to the directory containing pxdesign_v0.1.0.pt and the three "
            "Protenix checkpoints. See README.md."
        )
    w = pins["weights"]["checkpoint"]
    ckpt = os.path.join(ckpt_dir, model_name + ".pt" if model_name else w["file"])
    if not os.path.isfile(ckpt):
        raise SystemExit(f"[{TAG}] Checkpoint not found: {ckpt}. It is not downloaded automatically.")
    rec = {"checkpoint": ckpt, "required_in_dir": {}, "ccd_root": os.environ.get(CCD_ENV), "ccd_files": {}}
    # Exit here, since upstream would otherwise download missing files.
    for f in (pins["weights"].get("required_in_dir") or {}).get("files", {}):
        p = os.path.join(ckpt_dir, f)
        rec["required_in_dir"][f] = os.path.isfile(p)
        if not rec["required_in_dir"][f]:
            raise SystemExit(
                f"[{TAG}] File not found: {p}. It must be in the same directory as {w['file']} and is not "
                "downloaded automatically."
            )
    ccd = os.environ.get(CCD_ENV)
    if not ccd:
        raise SystemExit(f"[{TAG}] {CCD_ENV} is not set. Set it to the CCD cache directory. See README.md.")
    undated = all(os.path.isfile(os.path.join(ccd, f)) for f in ("components.cif", "components.cif.rdkit_mol.pkl"))
    for f in pins["ccd_cache"]["files"]:
        p = os.path.join(ccd, f)
        rec["ccd_files"][f] = os.path.isfile(p)
        if not rec["ccd_files"][f] and not (undated and f.startswith("components")):
            raise SystemExit(f"[{TAG}] CCD cache file not found: {p}. It is not downloaded automatically.")
    return rec


def upstream_argv(
    tasks: str,
    out_dir: str,
    ckpt_dir: str,
    option_argv: List[str],
    seeds: Optional[str],
    extra: Optional[List[str]] = None,
) -> List[str]:
    return [
        "-i", tasks, "-o", out_dir, *option_argv, *(["--seeds", seeds] if seeds else []),
        "--load_checkpoint_dir", ckpt_dir, *(extra or []),
    ]


# Options as in runner/cli.py:67-148 common_run_options.
COMMON_KEYS = {
    "-i": "input_json_path",
    "--input": "input_json_path",
    "-o": "dump_dir",
    "--dump_dir": "dump_dir",
    "--dtype": "dtype",
    "--N_sample": "N_sample",
    "--N_step": "N_step",
    "--eta_type": "eta_type",
    "--eta_min": "eta_min",
    "--eta_max": "eta_max",
}


def to_inference_argv(cli_argv: List[str]) -> List[str]:
    """Convert console-script args to `inference.main()` argv, as runner/cli.py:193-223 does."""
    from pxdesign.runner.cli import build_argv

    common, extra, i = {}, [], 0
    while i < len(cli_argv):
        a = cli_argv[i]
        if a in COMMON_KEYS and i + 1 < len(cli_argv):
            common[COMMON_KEYS[a]] = cli_argv[i + 1]
            i += 2
        else:
            extra.append(a)
            i += 1
    return build_argv(common, extra)


STAMP_KEYS = ("batch", "layernorm", "kernels")


def split_stamps(res: dict) -> dict:
    return {k: res.pop(k) for k in STAMP_KEYS if k in res}


def seed_list(seeds, derive, now_ns=None) -> List[int]:
    """Return the given seeds, or one clock-derived seed, as in runner/inference.py:233."""
    if seeds:
        return [int(s) for s in seeds]
    return [int(derive(time.time_ns() if now_ns is None else now_ns))]


def run(argv: List[str], seeds: List[int], det: int, log=print, on_runner=None) -> dict:
    """Run upstream inference with optional deterministic seeding, returning timings and stats."""
    # Read LAYERNORM_TYPE now, because upstream rewrites it later.
    layernorm_env = os.environ.get("LAYERNORM_TYPE") or None
    _det.apply_env(det)  # Must run before torch's first cuBLAS call.
    import torch  # noqa: F401
    from pxdesign.runner import inference as I
    from . import stamps

    t0 = time.perf_counter()
    argv = to_inference_argv(argv)
    configs = I.get_configs(argv)
    os.makedirs(configs.dump_dir, exist_ok=True)
    configs.input_json_path = I.process_input_file(configs.input_json_path, out_dir=configs.dump_dir)
    from urllib import request

    fetch, request.urlretrieve = request.urlretrieve, _no_download
    try:
        I.download_inference_cache(configs)
    finally:
        request.urlretrieve = fetch
    if I.DIST_WRAPPER.rank == 0:
        I.save_config(configs, os.path.join(configs.dump_dir, "config.yaml"))
        with open(configs.input_json_path, "r") as f:
            orig_inputs = json.load(f)
        for x in orig_inputs:
            I.convert_to_bioassembly_dict(x, configs.dump_dir)
        configs.input_json_path = os.path.join(configs.dump_dir, "input_tasks.json")
        with open(configs.input_json_path, "w") as f:
            json.dump(orig_inputs, f, indent=4)
    runner = I.InferenceRunner(configs)
    if on_runner is not None:
        on_runner(runner)
    load_s = time.perf_counter() - t0
    seed_recs, per_seed = [], {}
    # The seed list follows runner/inference.py:233 verbatim.
    seeds = seed_list(seeds or getattr(configs, "seeds", ()), I.derive_seed)
    n_items = len(runner.dataset)
    n_sample = int(configs.sample_diffusion.N_sample) if hasattr(configs, "sample_diffusion") else None
    chunk = configs.infer_setting.sample_diffusion_chunk_size if hasattr(configs, "infer_setting") else None
    ln_kind, ln_class = stamps.layernorm_of_model(runner.model)
    kernels = stamps.kernels_facts(
        layernorm_kind=ln_kind,
        ds4sci=stamps.truthy(getattr(configs, "use_deepspeed_evo_attention", False)),
        source="process",
    )
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        log(stamps.kernels(kernels))
    for s in seeds:
        log(f"----------Infer with seed {s}----------")
        seed_recs.append(_det.seed(s, det))
        t1 = time.perf_counter()
        runner._inference(s)
        per_seed[str(s)] = round(time.perf_counter() - t1, 3)
    return {
        "load_s": round(load_s, 3),
        "per_seed_s": per_seed,
        "n_items": n_items,
        "seeds": list(seeds),
        "det": int(det),
        "seeding": seed_recs,
        "dump_dir": configs.dump_dir,
        "N_sample": n_sample,
        "batch": stamps.batch_facts(n_sample or 0, chunk, n_items, len(seeds)),
        "layernorm": {"kind": ln_kind, "class": ln_class, "source": "model", "env": layernorm_env},
        "kernels": kernels,
    }
