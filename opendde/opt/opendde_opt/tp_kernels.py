"""Triangle attention and multiplication kernels for the row-sharded pair stack in `--mode big`.

Results are close to upstream's but not bit-identical.
"""

from __future__ import annotations

import atexit
import os
import sys

TAG = "opendde-opt tp"
KERNEL_WORDS: dict[str, str] = {"triatt": "tier:big", "trimul": "fpf_v4"}
_CORE_SERVE_DTYPES = ("torch.bfloat16", "torch.float16")  # Dtypes handled by opt_core's triangle-attention dispatch.
# Expected reasons for falling back to upstream triangle multiplication.
TRIMUL_EXPECTED = ("env_torch", "below_gate", "c=")
TRIATT_EXPECTED = ("kernel_torch",)  # Expected reason for falling back to upstream triangle attention.

TRIATT = {
    "kernel": None,
    "bound": 0,
    "calls": 0,
    "door": None,
    "door_calls": 0,
    "door_rows": {},
    "door_asides": {},
    "stage_word": None,
}
TRIMUL = {"kernels": None, "bound": 0, "modules": 0, "widths": {}, "refused": {}}
_TRIMUL_ATTR = "_odde_tp_trimul_fused"


class TpKernelRefused(RuntimeError):
    """Raised when the triangle attention kernel cannot be set up."""


def _attention_core(mha):
    """Return upstream's `_attention`, defined at opendde/model/triangular/layers.py:304-326."""
    mod = sys.modules.get(type(mha).__module__)
    core = getattr(mod, "_attention", None)
    if core is None or not callable(getattr(mha, "_prep_qkv", None)) or not callable(getattr(mha, "_wrap_up", None)):
        raise TpKernelRefused(
            f"tp_triatt ({KERNEL_WORDS['triatt']}): {type(mha).__module__}.{type(mha).__name__} is not supported "
            "(missing _prep_qkv, _wrap_up or module-level _attention)"
        )
    return core


def attention_dispatch(t, chunk_size=None):
    """Return a function that runs `t`'s triangle attention on one row batch."""
    import torch
    from opt_core.mem.rowpair import RowpairRefused, triatt as _ta

    kernel = KERNEL_WORDS["triatt"]
    mha = t.mha
    core = _attention_core(mha)
    qblock = int(chunk_size) if chunk_size else _ta.lever_rows("TRIATT_QBLOCK")
    if chunk_size and chunk_size < 64:  # Without the kernel, query blocks this small would be far too slow.
        qblock = 256
    try:
        dispatch = _ta.attention_core(
            lambda q_, k_, v_, b: core(q_, k_, v_, list(b)),
            kernel=kernel,
            scale=1.0,
            layout="bnhsd",
            mask_from="bias0",
            tri_bias="bias1",
            stock_qblock=qblock,
            expected=TRIATT_EXPECTED,
        )
    except RowpairRefused as e:
        raise TpKernelRefused(f"tp_triatt ({kernel}): {e}") from None
    TRIATT["kernel"] = kernel
    TRIATT["bound"] += 1
    TRIATT["stage_word"] = (os.environ.get("ROWPAIR_TRIATT_STAGE") or "per_call").strip()
    door = _provider_door()
    TRIATT["door"] = "odde_triattn_bind" if door is not None else None
    _register_exit_lines()
    if door is not None and not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32:
        # Our fp32 kernels would ignore `--enable_tf32 false`, so use upstream's attention.
        door, dispatch = None, lambda *args: _ta.attend_query_blocks(core, *args, qblock=32)

    def run(x_rows, mask_bias, tb):
        # Projections are [rows, H, N, d], with q already scaled as in layers.py:389-410.
        q, k, v = mha._prep_qkv(x_rows, x_rows)
        TRIATT["calls"] += 1
        o = None
        # Try `odde_triattn_bind` first for dtypes other than bf16 and fp16.
        if door is not None and str(q.dtype) not in _CORE_SERVE_DTYPES:
            try:
                o = door.serve(
                    q.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    tb.unsqueeze(0),
                    (mask_bias == 0)[None],
                    1.0,
                    stock5=lambda q5, k5, v5, b5, m5, *a, **kw: dispatch(
                        q5[0], k5[0], v5[0], [mask_bias, tb]
                    ).unsqueeze(0),
                )[0]
                TRIATT["door_calls"] += 1
            except door.Aside as e:
                r = str(e) or "aside"
                TRIATT["door_asides"][r] = TRIATT["door_asides"].get(r, 0) + 1
                o = None
        if o is None:
            o = dispatch(q, k, v, [mask_bias, tb])
        del q, k, v
        # Transpose to [rows, N, H, d], then apply gating and output projection as in layers.py:412-426.
        return mha._wrap_up(o.transpose(-2, -3), x_rows)

    return run


def _provider_door():
    """Return the `odde_triattn_bind` module if it is loaded and enabled, else None."""
    if os.environ.get("ODDE_TP_TRIATT_DOOR", "1").strip() == "0":
        TRIATT["door_asides"]["door_off"] = 0
        return None
    # Skip `odde_triattn_bind` when `ROWPAIR_TRIATT_CORE=torch`, so every batch uses upstream attention.
    if (os.environ.get("ROWPAIR_TRIATT_CORE") or "").strip() == "torch":
        TRIATT["door_asides"]["core_torch"] = 0
        return None
    tb_mod = sys.modules.get("odde_triattn_bind")
    if tb_mod is None or not callable(getattr(tb_mod, "serve", None)) or not hasattr(tb_mod, "Aside"):
        return None
    try:
        if callable(getattr(tb_mod, "active", None)) and not tb_mod.active():
            return None
    except Exception:  # noqa: BLE001
        return None
    return tb_mod


def trimul_provider(m, stock):
    """Return fused triangle-multiplication functions for `m`, or None if they can't be built."""
    prov = m.__dict__.get(_TRIMUL_ATTR)
    if prov is not None:
        TRIMUL["bound"] += 1
        return prov
    try:
        from opt_core.mem.rowpair import trimul_fused as _tf
        import odde_trimul_bind as _otb
    except ImportError as e:
        r = f"import:{getattr(e, 'name', None) or type(e).__name__}"
        TRIMUL["refused"][r] = TRIMUL["refused"].get(r, 0) + 1
        return None
    eps = float(getattr(m.layer_norm_in, "eps", 1e-5))
    if float(getattr(m.layer_norm_out, "eps", eps)) != eps:
        TRIMUL["refused"]["eps_unequal"] = TRIMUL["refused"].get("eps_unequal", 0) + 1
        return None
    prov = _tf.fused_trimul_fns(_otb.weights_of(m), stock, eps=eps)
    m.__dict__[_TRIMUL_ATTR] = prov
    TRIMUL["kernels"] = KERNEL_WORDS["trimul"]
    TRIMUL["bound"] += 1
    TRIMUL["modules"] += 1
    w = f"{int(getattr(prov, 'C_z', 0))}/{int(prov.C_h)}"
    TRIMUL["widths"][w] = TRIMUL["widths"].get(w, 0) + 1
    _register_exit_lines()
    return prov


def trimul_census() -> dict:
    c = dict(
        TRIMUL, served=0, fallback=0, fallback_by={}, facts={}, impl=None, k1_launches=0, k3_launches=0, unexpected={}
    )
    c["widths"], c["refused"] = dict(TRIMUL["widths"]), dict(TRIMUL["refused"])
    if TRIMUL["kernels"]:
        from opt_core.mem.rowpair import trimul_fused as _tf

        d = _tf.describe()
        c.update(
            served=int(d.get("served") or 0),
            fallback=int(d.get("fallback") or 0),
            fallback_by=dict(d.get("fallback_by") or {}),
            facts=dict(d.get("facts") or {}),
            impl=d.get("impl"),
            k1_launches=int(d.get("k1_launches") or 0),
            k3_launches=int(d.get("k3_launches") or 0),
        )
        c["unexpected"] = {r: n for r, n in c["fallback_by"].items() if not str(r).startswith(TRIMUL_EXPECTED)}
    return c


def trimul_census_line() -> str:
    c = trimul_census()
    f = c["facts"]
    return (
        f"TRIMUL kernels={c['kernels']} bound={c['bound']} modules={c['modules']} widths={_fb(c['widths'])} "
        f"served={c['served']} k1={c['k1_launches']} k3={c['k3_launches']} fallback={c['fallback']} "
        f"fallback_by={_fb(c['fallback_by'])} unit={f.get('unit') or '-'} cells={f.get('cells') or '-'} "
        f"k1_impl={f.get('k1_impl') or '-'} rows_table={f.get('rows_table') or '-'} refused={_fb(c['refused'])}"
    )


def triatt_census() -> dict:
    c = dict(TRIATT, served=0, fallback=0, fallback_by={}, impl=None, unexpected={})
    c["door_rows"], c["door_asides"] = dict(TRIATT.get("door_rows") or {}), dict(TRIATT.get("door_asides") or {})
    if TRIATT.get("door"):
        tb_mod = sys.modules.get(TRIATT["door"])
        try:
            c["door_rows"] = dict((tb_mod.describe() or {}).get("rows") or {}) if tb_mod is not None else c["door_rows"]
        except Exception:  # noqa: BLE001
            pass
    if TRIATT["kernel"] not in (None, "torch"):
        from opt_core.mem.rowpair import triatt as _ta

        d = _ta.describe_core()
        c.update(
            served=int(d.get("core_served") or 0),
            fallback=int(d.get("core_fallback") or 0),
            fallback_by=dict(d.get("fallback_by") or {}),
            impl=d.get("impl"),
        )
        c["unexpected"] = {r: n for r, n in c["fallback_by"].items() if r not in TRIATT_EXPECTED}
    return c


def _fb(d: dict) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted((d or {}).items())) or "none"


def triatt_census_line() -> str:
    c = triatt_census()
    door = "off" if "door_off" in (c.get("door_asides") or {}) else (c.get("door") or "none")
    return (
        f"TRIATT kernel={c['kernel']} bound={c['bound']} calls={c['calls']} served={c['served']} "
        f"fallback={c['fallback']} fallback_by={_fb(c['fallback_by'])} door={door} "
        f"door_calls={c.get('door_calls', 0)} door_rows={_fb(c.get('door_rows'))} door_asides="
        f"{_fb({k: v for k, v in (c.get('door_asides') or {}).items() if k != 'door_off'})}"
    )


def stats() -> dict:
    return {"triatt": dict(triatt_census()), "trimul": dict(trimul_census())}


def undeclared() -> list[str]:
    a = triatt_census()
    out = [f"tp_triatt ({a['kernel']}): unexpected fallback {_fb(a['unexpected'])}"] if a["unexpected"] else []
    b = trimul_census()
    if b["unexpected"]:
        out.append(f"tp_trimul ({b['kernels']}): unexpected fallback {_fb(b['unexpected'])}")
    return out


_EXIT_LINE = {"registered": False}


def _emit_exit_lines() -> None:
    try:
        if TRIATT["kernel"] not in (None, "torch"):
            from opt_core.mem.rowpair import triatt as _ta

            sys.stderr.write(f"[{TAG}] {triatt_census_line()}\n")
            _ta.emit_core_line(TAG)
        if TRIMUL["kernels"] or TRIMUL["refused"]:
            sys.stderr.write(f"[{TAG}] {trimul_census_line()}\n")
            if TRIMUL["kernels"]:
                from opt_core.mem.rowpair import trimul_fused as _tf

                _tf.emit_line(TAG)
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _register_exit_lines() -> None:
    if not _EXIT_LINE["registered"]:
        _EXIT_LINE["registered"] = True
        atexit.register(_emit_exit_lines)
