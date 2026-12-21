"""Multi-GPU (`--n_gpu`) settings for `big` mode."""

from __future__ import annotations

import os

from typing import Optional

from opt_core.mem import ngpu as NG

ENV_N_GPU = "PROTENIX_V1_OPT_N_GPU"
SCHEME = "rowpair"
SUPPORTED = (1, 2, 4, 8)
REFUSE_UNSERVED = "n_gpu={P} is not supported, expected one of {S}"


def from_environ(environ=None) -> Optional[str]:
    import os

    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_N_GPU) or "").strip()
    return v or None


def effective(cli_value=None, environ=None) -> int:
    """Return the GPU count from `--n_gpu`, the environment, or 1."""
    v = cli_value if cli_value not in (None, "") else from_environ(environ)
    return NG.check_n_gpu(1 if v is None else v)


def visible_devices() -> int:
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        return 0


REFUSE_WORLD = "n_gpu={P} does not match the launch world size {W}"


def launch_world() -> int:
    from opt_core.mem.rowpair import launch

    return int(launch.world_size())


def admit(n_gpu, mode: str, visible: Optional[int] = None) -> int:
    """Validate `n_gpu` against the mode, available GPUs and `SUPPORTED`, and return it.

    In a multi-process launch, an `n_gpu` above 1 must equal the world size.
    """
    p = NG.refuse_unless_big(n_gpu, mode)
    if p > 1:
        w = launch_world()
        if w > 1:
            if p != w:
                raise NG.NGpuRefused(REFUSE_WORLD.format(P=p, W=w))
        else:
            NG.refuse_unless_visible(p, visible_devices() if visible is None else visible)
    if p not in SUPPORTED:
        raise NG.NGpuRefused(REFUSE_UNSERVED.format(P=p, S=set(SUPPORTED)))
    return p


def fields(n_gpu) -> str:
    return NG.active_fields(n_gpu, SCHEME)


def record(n_gpu) -> dict:
    p = NG.check_n_gpu(n_gpu)
    return {"n_gpu": p, "sharding": NG.sharding_value(p, SCHEME)}


def mismatch_reason(requested: int, active) -> str:
    return f"reason=n_gpu_mismatch requested={int(requested)} active={active}"


def assert_ranks_report(requested: int, rank_logs) -> None:
    """Check that there is one log per requested rank and each reports `requested` GPUs."""
    logs = list(rank_logs)
    if len(logs) != int(requested):
        raise NG.NGpuRefused(mismatch_reason(requested, f"{len(logs)}_ranks"))
    want = fields(requested)
    for r, path in enumerate(logs):
        seen = None
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if " ACTIVE " in line and "n_gpu=" in line:
                        seen = line
                        break
        except OSError:
            seen = None
        if seen is None or f" {want}" not in seen:
            got = (
                "no_active_line"
                if seen is None
                else (seen.split("n_gpu=", 1)[1].split()[0] if "n_gpu=" in seen else "?")
            )
            raise NG.NGpuRefused(mismatch_reason(requested, f"rank{r}:{got}"))


# Single-GPU optimizations that the row-sharded path replaces.
SUPERSEDED_LEVERS = ("relp_lean", "recycle_carry", "diffusion_cond_chunk", "conf_head_chunk")


TP_EXPORTS = {  # Default environment variables for each rank of a multi-GPU run.
    "ROWPAIR_PARK_ZINIT": "recompute",
    "ROWPAIR_MSA_HOST": "rank0",
    "ROWPAIR_CONF_PARK_ZTRUNK": "1",
    "ROWPAIR_FREE_ZTRUNK": "1",
    "ROWPAIR_TRANSPOSE_INPLACE": "1",
    "ROWPAIR_RANK_THREADS": "auto",
    "ROWPAIR_HOST_SLAB": "lease",
    "ROWPAIR_TRIATT_STAGE": "once",
}


def regime_names() -> tuple:
    return tuple(TP_EXPORTS)


def large_input_regime(environ, n_gpu: int = 2) -> dict:
    """Export TP_EXPORTS defaults unless the caller already set them.

    Returns {name: (value, source)}.
    """
    out = {}
    for name, value in TP_EXPORTS.items():
        val = (environ.get(name) or "").strip()
        if val:
            out[name] = (val, "caller")
        else:
            environ[name] = value
            out[name] = (value, "n_gpu>1:tp_exports")
    return out
