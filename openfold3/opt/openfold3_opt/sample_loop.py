"""Run OpenFold3's diffusion and confidence stages in chunks of samples to save GPU memory."""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Dict, Mapping, Optional

LEVER = "sample_loop"
CHUNK = 1  # Default samples per pass.
SAMPLE_DIM = 1  # Per-sample outputs have shape [batch, sample, ...].
INVARIANT_KEYS = ("contact_probs",)  # Confidence outputs shared by all samples.
DEVICE_KEYS = ("plddt", "iptm", "ptm", "disorder", "has_clash", "sample_ranking_score", "gpde")
MIN_CORE = "0.4.4"
LAST: Dict[str, Any] = {}


def core():
    """Import opt_core.mem.sample_loop, raising if the installed opt_core lacks it."""
    try:
        from opt_core.mem import sample_loop as SL  # noqa: PLC0415
    except ImportError as e:
        try:
            import opt_core  # noqa: PLC0415

            v = getattr(opt_core, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            v = "unimportable"
        raise RuntimeError(
            f"the {LEVER} optimization requires opt_core.mem.sample_loop (opt_core >= {MIN_CORE}), which is missing "
            f"from the installed opt_core {v} ({type(e).__name__}: {e})"
        ) from e
    return SL


def plan_for(n_samples: int):
    return core().plan(int(n_samples), None, default_chunk=CHUNK)


def census_line(fields: Mapping[str, Any]) -> str:
    peaks = fields.get("sample_peaks_gb") or []
    ptxt = ",".join("na" if p is None else f"{p:g}" for p in peaks)
    return (
        f"[{LEVER}] samples={fields.get('samples')} chunk={fields.get('sample_chunk')} "
        f"source={fields.get('sample_chunk_source')} passes={fields.get('sample_passes')} "
        f"draw_order={fields.get('draw_order')} host={fields.get('sample_host')} "
        f"peak_gb={fields.get('sample_peak_gb')} peaks_gb=[{ptxt}]"
    )


def one_pass_fields(plan) -> Dict[str, Any]:
    return {
        "samples": plan.n_samples,
        "sample_chunk": plan.chunk,
        "sample_chunk_source": plan.source,
        "sample_passes": 1,
        "draw_order": plan.draw_order,
        "sample_host": "device",
        "sample_peak_gb": None,
        "sample_peaks_gb": [],
    }


def emit(
    fields: Mapping[str, Any],
    log: Optional[Callable[[str], None]],
    rank: int = 0,
    record_schedule: Optional[Callable[..., None]] = None,
) -> str:
    line = census_line(fields)
    LAST.clear()
    LAST.update(dict(fields))
    if log is not None:
        log(line)
    elif rank == 0:
        print(line, file=sys.stderr, flush=True)
    if record_schedule is not None:
        record_schedule(
            samples=fields["samples"],
            sample_chunk=fields["sample_chunk"],
            sample_chunk_source=fields["sample_chunk_source"],
            sample_passes=fields["sample_passes"],
            sample_draw_order=fields["draw_order"],
            sample_host=fields["sample_host"],
            sample_peak_gb=fields["sample_peak_gb"],
        )
    return line


def _split_invariant(
    conf: Dict[str, Any], keep: Dict[str, Any], chunk: slice, equal: Callable[[Any, Any], bool]
) -> Dict[str, Any]:
    """Pop sample-invariant outputs into `keep`, checking that later passes match the first."""
    out = dict(conf)
    for k in INVARIANT_KEYS:
        if k not in out:
            continue
        v = out.pop(k)
        if k in keep:
            if not equal(keep[k], v):
                raise core().SampleLoopRefused(
                    f"confidence output {k!r} should be the same for all samples but differs between passes (samples "
                    f"{chunk.start}:{chunk.stop})"
                )
        else:
            keep[k] = v
    return out


def run_rollout(
    plan,
    diffuse: Callable[[slice, Any], Any],
    confidence: Callable[[Any, slice], Dict[str, Any]],
    *,
    device,
    log: Callable[[str], None],
    rank: int = 0,
    record_schedule: Optional[Callable[..., None]] = None,
) -> Dict[str, Any]:
    """Run the diffusion and confidence stages of `OpenFold3._rollout` in chunks of samples."""
    import torch  # noqa: PLC0415

    SL = core()
    keep: Dict[str, Any] = {}

    def _rollout(chunk, draws):
        return diffuse(chunk, draws)

    def _confidence(x, chunk):
        aux = dict(confidence(x, chunk))
        conf = _split_invariant(aux.pop("_tp_confidence"), keep, chunk, torch.equal)
        return {"atom_positions_predicted": x, **aux, "_tp_confidence": conf}

    gen_device = device if (device is not None and str(device).startswith("cuda")) else None
    out = SL.run(plan, _rollout, _confidence, device=gen_device, sample_dim=SAMPLE_DIM, host=True, log=log)
    f = out.fields()
    emit(f, log, rank, record_schedule)
    result = dict(out.value)
    conf = dict(result.pop("_tp_confidence"))
    for k in INVARIANT_KEYS:
        if k in keep:
            conf[k] = keep[k]
    result = {k: (t.to(device) if isinstance(t, torch.Tensor) else t) for k, t in result.items()}
    for k in DEVICE_KEYS:  # Move the small per-sample confidence outputs back to the device.
        if isinstance(conf.get(k), torch.Tensor):
            conf[k] = conf[k].to(device)
    result["_tp_confidence"] = conf
    result["_sample_loop"] = f
    return result
