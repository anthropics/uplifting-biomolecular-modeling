"""Parse and validate `--n_gpu`, which shards the pair stack across GPUs in mode `big`."""

from __future__ import annotations

from typing import Optional, Tuple

from .report import EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

MODE = "big"  # Only mode accepting n_gpu > 1. Must match `ngpu.MEMORY_MODE`.
SHARDING = "rowpair"
N_GPU_SHIPPED: Tuple[int, ...] = (1, 2, 4, 8)
REFUSE_NOT_SHIPPED = "ERROR: n_gpu={P} is not supported, expected one of {{1,2,4,8}}"


class TpError(Exception):
    def __init__(self, msg: str, code: int = EXIT_NOT_ACTIVE):
        super().__init__(msg)
        self.code = code


def _ngpu():
    """Import opt_core.mem.ngpu, raising TpError if it is missing."""
    try:
        from opt_core.mem import ngpu
    except ImportError as e:
        raise TpError(
            f"core_missing:opt_core.mem.ngpu ({e}). Install opt_core with: pip install -e common/opt_core -e "
            "esmfold2/opt",
            EXIT_NOT_ACTIVE,
        ) from None
    return ngpu


def __getattr__(name):
    if name == "ngpu":
        return _ngpu()
    raise AttributeError(f"module 'esmfold2_opt.tp' has no attribute {name!r}")


def n_gpu_requested(arg) -> int:
    if arg is None or (isinstance(arg, str) and arg.strip() == ""):
        return 1
    try:
        return _ngpu().check_n_gpu(arg.strip() if isinstance(arg, str) else arg)
    except ValueError as e:
        raise TpError(f"--n_gpu: {e}", EXIT_USAGE) from e


def not_for_route(p: int = 1) -> dict:
    """Return the optimizations disabled when running on `p` GPUs."""
    if int(p) <= 1:
        return {}
    from .rowpair import not_for_route as _nfr

    return _nfr(int(p))


def for_route(p: int = 1) -> tuple:
    """Return the optimizations added when running on `p` GPUs."""
    if int(p) <= 1:
        return ()
    from .rowpair import for_route as _fr

    return tuple(_fr(int(p)))


def eager_under_sharding(p: int = 1) -> dict:
    if int(p) <= 1:
        return {}
    from .rowpair import EAGER_UNDER_SHARDING as _E

    return dict(_E)


def active_fields(p: int = 1) -> str:
    return _ngpu().active_fields(int(p), SHARDING)


def refusal(mode: str, p: int) -> Tuple[Optional[str], int]:
    """Return (error message, exit code), or (None, EXIT_OK) if allowed."""
    ngpu = _ngpu()
    try:
        p = ngpu.refuse_unless_big(p, mode)
    except ngpu.NGpuRefused as e:
        return str(e.reason), EXIT_USAGE
    except ValueError as e:
        return f"--n_gpu: {e}", EXIT_USAGE
    if p not in N_GPU_SHIPPED:
        return REFUSE_NOT_SHIPPED.format(P=p), EXIT_NOT_ACTIVE
    return None, EXIT_OK


def precheck(mode: str, n_gpu_arg) -> int:
    p = n_gpu_requested(n_gpu_arg)
    why, code = refusal(mode, p)
    if why:
        raise TpError(why, code)
    return p


def lever_line(p: int = 1) -> str:
    ngpu = _ngpu()
    from opt_core.report import lever_line as _lever_line
    from .report import TAG

    fields = dict(ngpu.active_pairs(int(p), SHARDING))
    if int(p) > 1:
        return _lever_line(
            TAG,
            "n_gpu",
            "on",
            impl="esmfold2_opt.rowpair",
            origin="kit",
            strategy=ngpu.TP_LEVER,
            shipped=",".join(str(x) for x in N_GPU_SHIPPED),
            mode=MODE,
            tier="2",
            **fields,
        )
    return _lever_line(
        TAG,
        "n_gpu",
        "off",
        reason="n_gpu=1:single_gpu_line",
        impl="esmfold2_opt.tp",
        origin="kit",
        strategy=ngpu.TP_LEVER,
        shipped=",".join(str(x) for x in N_GPU_SHIPPED),
        mode=MODE,
        **fields,
    )
