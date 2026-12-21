"""Row-chunked TriangleMultiplication for AlphaFold 2, to reduce memory.

The modules, parameter names and per-element arithmetic are upstream's. The triangle einsum and its
output gating run on `rows` output rows at a time. Install the class before the model is traced,
since the Evoformer looks it up at call time. Per-block matmul shapes differ from upstream's, so
bit-identical output is not guaranteed.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional, Tuple

from .. import Ledger, MemLeverRefused
from . import _lazy

LEVER = "trimul_chunk"
OUTGOING = "ikc,jkc->ijc"
INCOMING = "kjc,kic->ijc"
MAX_SHAPES = 64
NUMERICS_CLASS = "complete_contraction"
LIBRARY = (
    "alphafold.model.modules",
    "alphafold.model.mapping",
    "alphafold.model.common_modules",
    "alphafold.model.utils",
)


def stock_modules(lever: str = LEVER) -> Tuple[Any, Any, Any, Any]:
    """Import the AlphaFold model library, or raise MemLeverRefused."""
    out = []
    for name in LIBRARY:
        try:
            out.append(importlib.import_module(name))
        except ImportError as e:
            raise MemLeverRefused(lever, f"{name} not importable ({e})") from None
    return tuple(out)  # type: ignore[return-value]


def form_of(base: Any, lever: str = LEVER) -> str:
    """Detect whether `base` has separate fused and unfused methods or just `__call__`."""
    if callable(getattr(base, "_fused_triangle_multiplication", None)) and callable(
        getattr(base, "_triangle_multiplication", None)
    ):
        return "fused+unfused"
    if callable(getattr(base, "__call__", None)) and hasattr(base, "__init__"):
        return "call"
    raise MemLeverRefused(
        lever,
        f"{getattr(base, '__name__', base)!s}: neither _fused_triangle_multiplication/_triangle_multiplication "
        "nor a __call__ body to chunk",
    )


def check(lever: str = LEVER) -> Dict[str, str]:
    """Check that the installed TriangleMultiplication can be chunked."""
    modules, mapping, common_modules, _utils = stock_modules(lever)
    base = getattr(modules, "TriangleMultiplication", None)
    if base is None:
        raise MemLeverRefused(lever, "alphafold.model.modules has no TriangleMultiplication")
    for fn in ("sharded_apply", "inference_subbatch"):
        if not callable(getattr(mapping, fn, None)):
            raise MemLeverRefused(lever, f"alphafold.model.mapping has no {fn}")
    if not callable(getattr(common_modules, "Linear", None)):
        raise MemLeverRefused(lever, "alphafold.model.common_modules has no Linear")
    form = form_of(base, lever)
    if form == "fused+unfused" and not callable(getattr(modules, "_layer_norm", None)):
        raise MemLeverRefused(lever, "alphafold.model.modules has no _layer_norm")
    import hashlib  # noqa: PLC0415

    with open(getattr(modules, "__file__", ""), "rb") as fh:
        library_sha = hashlib.sha256(fh.read()).hexdigest()
    return {
        "form": form,
        "layer_norm": "common_modules.LayerNorm" if hasattr(common_modules, "LayerNorm") else "hk.LayerNorm",
        "library": "modules:" + library_sha[:12],
        "library_sha256": library_sha,
    }


def chunked_class(
    base: Any,
    rows: int,
    ledger: Optional[Ledger] = None,
    shapes: Optional[List[Dict[str, Any]]] = None,
    lever: str = LEVER,
):
    """Return a subclass of `base` that computes `rows` output rows at a time."""
    rows = int(rows)
    if rows < 1:
        raise MemLeverRefused(lever, f"rows must be a positive integer, got {rows}")
    modules, mapping, common_modules, utils = stock_modules(lever)
    hk = _lazy.haiku(lever)
    jax = _lazy.jax(lever)
    jnp = _lazy.jnp(lever)
    form = form_of(base, lever)
    ledger = ledger if ledger is not None else Ledger()
    shapes = shapes if shapes is not None else []
    # Use the installed AlphaFold's LayerNorm class for the unfused path's norms.
    unfused_norm = getattr(common_modules, "LayerNorm", None) or hk.LayerNorm

    def _record(n: int, chunked: bool, equation: str, which: str) -> None:
        ledger.count(f"{lever}_{'chunked' if chunked else 'stock'}_traces")
        if len(shapes) < MAX_SHAPES:
            shapes.append({"n": int(n), "rows": rows, "chunked": bool(chunked), "equation": equation, "form": which})

    def _guard(self, act, which: str) -> Optional[str]:
        """Return the equation to chunk, or None to run upstream's body."""
        n = int(act.shape[0])
        equation = str(self.config.equation).replace(" ", "")
        from . import haiku as _rp_haiku  # noqa: PLC0415

        if _rp_haiku.in_region():
            raise MemLeverRefused(
                lever, "trimul_chunk cannot be used inside a row-sharded region (n_gpu>1). Enable only one of them."
            )
        if rows >= n or hk.running_init():
            _record(n, False, equation, which)
            return None
        if equation not in (OUTGOING, INCOMING):
            raise MemLeverRefused(lever, f"unsupported equation {equation!r}, expected {OUTGOING!r} or {INCOMING!r}")
        _record(n, True, equation, which)
        return equation

    def _unfused_rows(self, act, mask3, equation: str):
        """Run the unfused body in row blocks, with upstream's parameter names."""
        c, gc = self.config, self.global_config
        outgoing = equation == OUTGOING
        layer_norm_input = unfused_norm(axis=[-1], create_scale=True, create_offset=True, name="layer_norm_input")
        left_projection = common_modules.Linear(c.num_intermediate_channel, name="left_projection")
        right_projection = common_modules.Linear(c.num_intermediate_channel, name="right_projection")
        left_gate = common_modules.Linear(
            c.num_intermediate_channel, bias_init=1.0, initializer=utils.final_init(gc), name="left_gate"
        )
        right_gate = common_modules.Linear(
            c.num_intermediate_channel, bias_init=1.0, initializer=utils.final_init(gc), name="right_gate"
        )
        center_layer_norm = unfused_norm(axis=[-1], create_scale=True, create_offset=True, name="center_layer_norm")
        output_channel = int(act.shape[-1])
        output_projection = common_modules.Linear(
            output_channel, initializer=utils.final_init(gc), name="output_projection"
        )
        gating_linear = common_modules.Linear(
            output_channel, bias_init=1.0, initializer=utils.final_init(gc), name="gating_linear"
        )

        def left(a, m):
            a = layer_norm_input(a)
            return (m * left_projection(a)) * jax.nn.sigmoid(left_gate(a))

        def right(a, m):
            a = layer_norm_input(a)
            return (m * right_projection(a)) * jax.nn.sigmoid(right_gate(a))

        whole = mapping.sharded_apply(right if outgoing else left, rows, in_axes=0, out_axes=0)(act, mask3)

        def output_rows(act_op, act_rows, mask_op):
            if outgoing:
                out = jnp.einsum(c.equation, left(act_op, mask_op), whole)
            else:
                out = jnp.einsum(c.equation, whole, right(act_op, mask_op))
            out = output_projection(center_layer_norm(out))
            return out * jax.nn.sigmoid(gating_linear(layer_norm_input(act_rows)))

        op_axis = 0 if outgoing else 1
        return mapping.sharded_apply(output_rows, rows, in_axes=(op_axis, 0, op_axis), out_axes=0)(act, act, mask3)

    def _fused_rows(self, left_act, mask3, equation: str):
        """Run the fused body in row blocks, with upstream's parameter names."""
        c, gc = self.config, self.global_config
        ci = int(c.num_intermediate_channel)
        output_channel = int(left_act.shape[-1])
        norm_in = modules._layer_norm(axis=-1, name="left_norm_input")
        projection = common_modules.Linear(2 * ci, name="projection")
        gate = common_modules.Linear(2 * ci, name="gate", bias_init=1.0, initializer=utils.final_init(gc))
        center_norm = modules._layer_norm(axis=-1, name="center_norm")
        output_projection = common_modules.Linear(
            output_channel, initializer=utils.final_init(gc), name="output_projection"
        )
        gating_linear = common_modules.Linear(
            output_channel, bias_init=1.0, initializer=utils.final_init(gc), name="gating_linear"
        )

        def proj_rows(z_rows, mask_rows):  # [R, N, c_z], [R, N, 1] -> ([R, N, c_i], [R, N, c_i])
            a = norm_in(z_rows)
            p = mask_rows * projection(a)
            p = p * jax.nn.sigmoid(gate(a))
            return p[..., :ci], p[..., ci:]

        left_proj, right_proj = mapping.inference_subbatch(
            proj_rows, rows, batched_args=[left_act, mask3], nonbatched_args=[], low_memory=True
        )

        if equation == OUTGOING:

            def out_rows(z_rows, l_rows):
                act = jnp.einsum(c.equation, l_rows, right_proj)
                act = output_projection(center_norm(act))
                return act * jax.nn.sigmoid(gating_linear(norm_in(z_rows)))

            return mapping.sharded_apply(out_rows, shard_size=rows, in_axes=(0, 0), out_axes=0)(left_act, left_proj)

        def out_rows_in(z_rows, r_cols):
            act = jnp.einsum(c.equation, left_proj, r_cols)
            act = output_projection(center_norm(act))
            return act * jax.nn.sigmoid(gating_linear(norm_in(z_rows)))

        return mapping.sharded_apply(out_rows_in, shard_size=rows, in_axes=(0, 1), out_axes=0)(left_act, right_proj)

    if form == "fused+unfused":

        class TriangleMultiplication(base):  # noqa: N801  # Keep upstream's class name.
            _rowchunk_rows = rows

            @hk.transparent  # Keep sub-modules in the module's own scope, as upstream does.
            def _fused_triangle_multiplication(self, left_act, left_mask):
                equation = _guard(self, left_act, "fused")
                if equation is None:
                    return super()._fused_triangle_multiplication(left_act, left_mask)
                return _fused_rows(self, left_act, left_mask[..., None], equation)

            @hk.transparent
            def _triangle_multiplication(self, left_act, left_mask):
                equation = _guard(self, left_act, "unfused")
                if equation is None:
                    return super()._triangle_multiplication(left_act, left_mask)
                return _unfused_rows(self, left_act, left_mask[..., None], equation)
    else:

        class TriangleMultiplication(base):  # noqa: N801
            _rowchunk_rows = rows

            def __call__(self, act, mask, is_training=True):
                equation = _guard(self, act, "call")
                if equation is None:
                    return super().__call__(act, mask, is_training=is_training)
                return _unfused_rows(self, act, mask[..., None], equation)

    TriangleMultiplication.__qualname__ = getattr(base, "__qualname__", "TriangleMultiplication")
    TriangleMultiplication.__module__ = getattr(base, "__module__", TriangleMultiplication.__module__)
    return TriangleMultiplication


def transient_bytes(n_rows: int, rows: int, c_z: int, c_i: int, itemsize: int) -> Dict[str, int]:
    """Estimate per-call bytes for the whole operand, one block and the output."""
    n, r, cz, ci, b = int(n_rows), int(rows), int(c_z), int(c_i), int(itemsize)
    whole = n * n * ci * b
    block = r * n * (2 * cz + 2 * ci) * b
    return {
        "whole_operand": whole,
        "block_intermediates": block,
        "output": n * n * cz * b,
        "total": whole + block + n * n * cz * b,
    }
