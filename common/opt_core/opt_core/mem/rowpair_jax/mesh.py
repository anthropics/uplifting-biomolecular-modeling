"""Device mesh and memory checks for the row-sharded pair stack."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .. import MemLeverRefused
from .. import ngpu as _ngpu
from . import AXIS, LEVER, _lazy

MEM_FRACTION_VARS = ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_CLIENT_MEM_FRACTION")
PREALLOCATE_VAR = "XLA_PYTHON_CLIENT_PREALLOCATE"
ALLOCATOR_VAR = "XLA_PYTHON_CLIENT_ALLOCATOR"


class RowMesh:
    """1-D JAX mesh over `n_gpu` devices, plus per-device memory and hardware info."""

    def __init__(
        self,
        mesh: Any,
        axis: str,
        n_gpu: int,
        devices: Sequence[Any],
        visible: int,
        facts: List[Dict[str, Any]],
        lever: str,
    ):
        self.mesh = mesh
        self.axis = str(axis)
        self.n_gpu = int(n_gpu)
        self.devices = list(devices)
        self.visible = int(visible)
        self.facts = list(facts)
        self.lever = str(lever)

    @property
    def size(self) -> int:
        return self.n_gpu

    def kinds(self) -> List[str]:
        out: List[str] = []
        for f in self.facts:
            k = str(f.get("kind", "unknown"))
            if k not in out:
                out.append(k)
        return out

    def describe(self) -> Dict[str, Any]:
        def tok(s: Any) -> str:
            return str(s).replace(" ", "_")

        limits = [f"d{f['id']}:{f['bytes_limit']}" for f in self.facts if f.get("bytes_limit") is not None]
        totals = [f"d{f['id']}:{f['total_bytes']}" for f in self.facts if f.get("total_bytes") is not None]
        sms = []
        for f in self.facts:
            v = str(f.get("sm") or "unknown")
            if v not in sms:
                sms.append(v)
        frac = self.pool_fraction()
        return {
            "n_gpu": self.n_gpu,
            "axis": self.axis,
            "visible": self.visible,
            "platform": tok(self.facts[0].get("platform", "unknown")) if self.facts else "unknown",
            "devices": ",".join(f"d{f['id']}" for f in self.facts) or "none",
            "device_kind": ",".join(tok(k) for k in self.kinds()) or "unknown",
            "sm": ",".join(sms) or "unknown",
            "xla_pool_limit": ",".join(limits) if limits else "unavailable",
            "device_total_bytes": ",".join(totals) if totals else "unavailable",
            "xla_pool_fraction": "unavailable" if frac is None else f"{frac:.3f}",
        }

    def pool_fraction(self) -> Optional[float]:
        """Return the largest fraction of a GPU's memory that XLA may use, or None if unknown."""
        vals = [
            f["bytes_limit"] / float(f["total_bytes"])
            for f in self.facts
            if f.get("bytes_limit") and f.get("total_bytes")
        ]
        return max(vals) if vals else None


def explicit_n_gpu(n_gpu: Any) -> int:
    return _ngpu.check_n_gpu(n_gpu)


def device_facts(devices: Sequence[Any]) -> List[Dict[str, Any]]:
    """Collect each device's platform, device kind, compute capability and memory stats."""
    out: List[Dict[str, Any]] = []
    for pos, d in enumerate(devices):
        stats: Optional[Mapping[str, Any]] = None
        try:
            ms = d.memory_stats()
            stats = ms if isinstance(ms, Mapping) else None
        except Exception:  # noqa: BLE001
            stats = None

        def g(k: str):
            return None if stats is None else (int(stats[k]) if k in stats and stats[k] is not None else None)

        rec = {
            "id": int(getattr(d, "id", pos)),
            "platform": str(getattr(d, "platform", "unknown")),
            "kind": str(getattr(d, "device_kind", "unknown")),
            "process_index": int(getattr(d, "process_index", 0) or 0),
            "bytes_limit": g("bytes_limit"),
            "bytes_in_use": g("bytes_in_use"),
            "peak_bytes_in_use": g("peak_bytes_in_use"),
            "total_bytes": None,
            "sm": None,
            "total_source": "not_gpu",
        }
        if rec["platform"] == "gpu":
            from ... import arch, jax_arch  # noqa: PLC0415

            local = getattr(d, "local_hardware_id", None)
            mem = arch.device_memory(int(local) if isinstance(local, int) else int(rec["id"]))
            sm, _info = jax_arch.jax_sm(d)
            rec.update(
                total_bytes=mem.get("total_bytes"),
                sm=sm,
                total_source=str(mem.get("source") or "unknown").replace(" ", "_"),
            )
        out.append(rec)
    return out


REFUSE_P1 = "n_gpu=1 does not use a device mesh"
REFUSE_PLATFORM = "no JAX devices found on the expected platform (n_gpu={P} platform={found} expected={platform})"


def build(
    n_gpu: Any,
    *,
    platform: str = "gpu",
    axis: str = AXIS,
    lever: str = LEVER,
    devices: Optional[Sequence[Any]] = None,
    require_local: bool = True,
    _allow_single_device_mesh: bool = False,
) -> RowMesh:
    """Build a 1-D mesh over the first `n_gpu` devices of `platform`.

    `n_gpu=1` is rejected, as it needs no mesh.
    """
    n = explicit_n_gpu(n_gpu)
    if n == 1 and not _allow_single_device_mesh:
        raise _ngpu.NGpuRefused(REFUSE_P1)
    jax = _lazy.jax(lever)
    np = _lazy.np(lever)
    Mesh, _NamedSharding, _P = _lazy.sharding(lever)
    if devices is None:
        try:
            devs = list(jax.devices())
        except Exception as e:  # noqa: BLE001
            raise MemLeverRefused(lever, f"n_gpu={n}: jax.devices() failed ({e!r})") from None
    else:
        devs = list(devices)
    found = sorted({str(getattr(d, "platform", "unknown")) for d in devs})
    of_platform = [d for d in devs if str(getattr(d, "platform", "unknown")) == str(platform)]
    if devs and not of_platform:
        raise _ngpu.NGpuRefused(REFUSE_PLATFORM.format(P=n, found=",".join(found), platform=platform))
    visible = len(of_platform)
    if visible < n:
        _ngpu.refuse_unless_visible(n, visible)
        raise _ngpu.NGpuRefused(_ngpu.visible_refusal(n, visible))
    chosen = of_platform[:n]
    if require_local:
        pi = jax.process_index() if hasattr(jax, "process_index") else 0
        foreign = [str(d) for d in chosen if int(getattr(d, "process_index", pi) or 0) != int(pi)]
        if foreign:
            raise MemLeverRefused(
                lever,
                f"n_gpu={n}: devices {','.join(foreign)} belong to another process. Only single-process "
                "multi-GPU runs are supported.",
            )
    mesh = Mesh(np.array(chosen), (str(axis),))
    return RowMesh(mesh, str(axis), n, chosen, visible, device_facts(chosen), lever)


def refuse_mode(mode: str, n_gpu: Any) -> int:
    """Return `n_gpu` if it is 1 or the mode is `big`, else raise.

    Sharding reorders the pair GEMM accumulation, so results are not bit-exact.
    """
    return _ngpu.refuse_unless_big(n_gpu, mode)


def xla_memory_env(environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Return the XLA client memory settings from the environment, for logging."""
    from ..peak import xla_effective, xla_env  # noqa: PLC0415

    env = xla_env(os.environ if environ is None else environ)

    def rd(k: str) -> str:
        v = env.get(k)
        return "unset" if v is None or str(v).strip() == "" else str(v).strip().replace(" ", "_")

    eff = xla_effective(env)
    frac = eff.get("mem_fraction")
    return {
        "prealloc": rd(PREALLOCATE_VAR),
        "mem_fraction": rd(MEM_FRACTION_VARS[0]),
        "client_mem_fraction": rd(MEM_FRACTION_VARS[1]),
        "allocator": rd(ALLOCATOR_VAR),
        "xla_effective_fraction": "unknown" if frac is None else f"{float(frac):g}",
    }


def mem_fraction_gate(
    rmesh: RowMesh, ceilings: Mapping[int, float], environ: Optional[Mapping[str, str]] = None
) -> Dict[str, Any]:
    """Raise if XLA's share of GPU memory exceeds the ceiling for this device count.

    NCCL needs free memory outside XLA's pool.
    """
    n = int(rmesh.n_gpu)
    keys = sorted(int(k) for k in ceilings if int(k) <= n)
    frac = rmesh.pool_fraction()
    rec: Dict[str, Any] = {
        "mem_fraction_ceiling": "none",
        "xla_pool_fraction": "unavailable" if frac is None else float(f"{frac:.4f}"),
    }
    if not keys:
        return rec
    c = float(ceilings[keys[-1]])
    rec["mem_fraction_ceiling"] = c
    env = xla_memory_env(environ)
    if frac is None:
        raise MemLeverRefused(
            rmesh.lever,
            f"refused: n_gpu={n} requires an XLA memory pool fraction <= {c}, but the pool limit cannot be read on "
            f"this backend (env {MEM_FRACTION_VARS[0]}={env['mem_fraction']} "
            f"{MEM_FRACTION_VARS[1]}={env['client_mem_fraction']})",
        )
    if frac > c + 1e-6:
        raise MemLeverRefused(
            rmesh.lever,
            f"refused: n_gpu={n} requires an XLA memory pool fraction <= {c}, got {frac:.3f} (env "
            f"{MEM_FRACTION_VARS[0]}={env['mem_fraction']} {MEM_FRACTION_VARS[1]}={env['client_mem_fraction']})",
        )
    return rec
