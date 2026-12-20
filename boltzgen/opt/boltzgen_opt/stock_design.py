"""Run one upstream BoltzGen pipeline step for mode `off` in a clean subprocess.

The environment is checked for optimization code before upstream is imported.

`SEED_LINE` must match the seeding calls in bg_inproc.py.
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional

from opt_core import stock_proof

from . import TAG, print_fresh

PREFIX = f"[{TAG} stock]"
EXIT_NOT_STOCK = stock_proof.EXIT_NOT_STOCK
SEED_LINE = (
    "pl.seed_everything(seed, workers=True); random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed)"
)
MAIN_REL = ("resources", "main.py")
NO_SEED = "none"


def main_py() -> str:
    import boltzgen  # noqa: WPS433  # Import only after the environment check.

    return os.path.join(os.path.dirname(os.path.abspath(boltzgen.__file__)), *MAIN_REL)


def seed_default_rng(np) -> None:
    """Patch `np.random.default_rng` so unseeded calls derive a seed from numpy's global state.

    The derivation must match the one in bg_hook.py.
    """
    import hashlib

    orig, calls = np.random.default_rng, {}

    def seeded_default_rng(seed=None, *a, **kw):
        if seed is None:
            st = np.random.get_state()
            key = np.asarray(st[1], dtype=np.uint32).tobytes()
            k = (os.getpid(), hashlib.sha256(key).digest()[:8])
            calls[k] = calls.get(k, 0) + 1
            seed = int.from_bytes(
                hashlib.sha256(key + int(st[2]).to_bytes(4, "little") + calls[k].to_bytes(8, "little")).digest()[:4],
                "little",
            ) & (2**31 - 1)
        return orig(seed, *a, **kw)

    np.random.default_rng = seeded_default_rng


def run_step(seed: Optional[int], config: str) -> None:
    """Seed the RNGs if `seed` is given, then run upstream's `main` on `config`."""
    import importlib.util

    if seed is not None:
        import random
        import numpy as np
        import torch
        import pytorch_lightning as pl

        # Give each rank that Lightning launches its own seed so ranks don't repeat designs.
        if os.environ.get("PL_GLOBAL_SEED") == str(seed) and (rank := int(os.environ.get("LOCAL_RANK", 0))):
            seed = random.Random(f"{seed} {rank}").randrange(2**32)
        exec(SEED_LINE, {"pl": pl, "random": random, "np": np, "torch": torch, "seed": seed})
        seed_default_rng(np)
        # Give each srun task its own PL_GLOBAL_SEED, since Lightning reseeds from it on several GPUs.
        if rank := int(os.environ.get("SLURM_PROCID", 0)):
            from pytorch_lightning.plugins.environments import SLURMEnvironment

            if SLURMEnvironment.detect():
                os.environ["PL_GLOBAL_SEED"] = str(random.Random(f"{seed} {rank}").randrange(2**32))
    path = main_py()
    spec = importlib.util.spec_from_file_location("boltzgen_main", path)
    # Keep the module alive until exit, or files it leaves open can lose data.
    m = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.main(config, [])


def parse_seed(word: str) -> Optional[int]:
    return None if word == NO_SEED else int(word)


def main(argv: Optional[List[str]] = None) -> int:
    a, stock = stock_proof.parse_stock_argv(
        list(sys.argv[1:] if argv is None else argv), prog="python -s -m boltzgen_opt.stock_design"
    )
    proof = stock_proof.env_proof(env_absent=a.env_absent, kit_dirs=a.kit_dirs, module_prefixes=a.module_prefixes)
    proof["step"] = os.environ.get("BOLTZGEN_PIPELINE_STEP")
    proof["pid"] = os.getpid()
    stock_proof.write_proof(a.proof_json, proof)
    if not proof["ok"]:
        print_fresh(f"{PREFIX} NOT STOCK: {stock_proof.violations_sentence(proof)}")
        print_fresh(
            f"{PREFIX} ERROR: the original BoltzGen step requires a clean environment, isolated from the kits "
            f"(exit code {EXIT_NOT_STOCK})"
        )
        return EXIT_NOT_STOCK
    if len(stock) != 2:
        print_fresh(f"{PREFIX} usage: ... -- <seed|none> <config.yaml>")
        return 2
    seed, config = parse_seed(stock[0]), stock[1]
    print_fresh(
        f"{PREFIX} environment proven clean; step={proof['step']} seed={NO_SEED if seed is None else seed} "
        f"config={config} {stock_proof.clean_sentence(proof)}"
    )
    run_step(seed, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
