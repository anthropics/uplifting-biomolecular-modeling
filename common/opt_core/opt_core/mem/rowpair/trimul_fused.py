"""Fused Triton kernels for the row-sharded triangle multiplicative update.

Unsupported dtypes or channel widths, and inputs shorter than `min_tokens`, fall back to the torch
functions. Results are close to those of the torch functions, not identical. The fallback decision
depends only on values that are the same on every rank, so all ranks agree. Each rank also checks
each kernel against PyTorch before its first use, and skips a kernel that fails.
"""

from __future__ import annotations

import copy
import os
import sys
from typing import Any, Mapping, Optional

from ... import cell_census
from ...counters import Ledger
from ...kernels import fpf_trimul_v4 as UNIT
from ...kernels import safe_settings as SAFE
from ...trimul_weights import BIAS_KEYS, WEIGHT_KEYS, random_weights
from . import RowpairRefused
from .evidence import record_schedule
from .trimul import TriMulFns

__all__ = [
    "LEVER", "KERNEL", "ENV_KERNELS", "KERNEL_WORDS", "DEFAULT_MIN_TOKENS", "SAFE_LEVER", "LEDGER", "FusedTriMulFns",
    "fused_trimul_fns", "pointer_row", "resolve_cells", "emit_line", "describe", "SUPPORTED_C", "ROWS_UNIT",
    "ROWS_SAFE_LEVER", "rows_widths", "resolve_rows",
]

LEVER = "F2.trimul_rows"
KERNEL = UNIT.__name__.rsplit(".", 1)[1]
ENV_KERNELS = "ROWPAIR_TRIMUL_KERNELS"  # Set to `torch` to disable the fused kernels.
KERNEL_WORDS = ("fpf_v4", "torch")
DEFAULT_MIN_TOKENS = 2048
SAFE_LEVER = "pair_fused:trimul"
SUPPORTED_C = (128, 256)  # Channel widths supported by the fpf_trimul_v4 kernels.
ROWS_UNIT = KERNEL.replace("_v4", "_rows")  # Name of the kernel package for the other supported widths.
ROWS_SAFE_LEVER = "pair_fused:trimul_rows"
LEDGER = Ledger(LEVER, impl=KERNEL, origin="core")
_PRINTED = set()
_COUNTS = {"k1": 0, "k3": 0}
_PASSED = {}  # Self-test result of each kernel in this process.


def _log_once(key: str, msg: str) -> None:
    if key not in _PRINTED:
        _PRINTED.add(key)
        sys.stderr.write("[opt_core.rowpair] trimul_rows %s\n" % msg)
        sys.stderr.flush()


def _noise(block):
    """Return small random values shaped like a block's first rows, without using the global random state."""
    import torch

    rows = block[: 16 + len(block) % 16]  # With the same remainder, Triton reuses the real call's compiled kernel.
    return block.new_empty(rows.shape).normal_(std=1 / 16, generator=torch.Generator(block.device).manual_seed(0))


def _kernels():
    """Import the fpf_trimul_v4 kernels lazily so Triton and torch load only on first use."""
    from ...kernels.fpf_trimul_v4 import cells as C, kernels as K

    return K, C


def _rows_face():
    from ...kernels import fpf_trimul_rows as R

    return R


def _rows_kernels():
    from ...kernels.fpf_trimul_rows import kernels as RK

    return RK


def rows_widths(C_z: int, C_h: int) -> str:
    """Return which kernels support (C_z, C_h): "v4", "rows" or "none"."""
    if int(C_z) in SUPPORTED_C and int(C_h) in SUPPORTED_C:
        return "v4"
    W = _rows_face().WIDTHS
    return "rows" if (int(C_z) in W and int(C_h) in W) else "none"


def resolve_rows(cc: str, C_z: int, C_h: int, table: Optional[Mapping] = None, allow_unmeasured: Optional[bool] = None):
    """Look up the launch configs for the fpf_trimul_rows kernels.

    Depends only on the table and environment, so every rank gets the same answer.
    """
    R = _rows_face()
    t = table if table is not None else R.load_table()
    sel = R.select(t, cc, C_z, C_h, allow_unmeasured=allow_unmeasured)
    if not sel.served:
        return sel, None, None, None, False
    k1a, k1b, k3 = R.tiles(sel.cell)
    return sel, k1a, k1b, k3, R.b_direct(sel.cell)


def _cc(device) -> str:
    import torch

    return "%d.%d" % torch.cuda.get_device_capability(device)


def _cell_key(c: dict) -> str:
    return "%s,%s,%s,%s" % (c.get("BM"), c.get("BN"), c.get("num_warps"), c.get("num_stages"))


def pointer_row(table: Mapping, cc: str, exact_key: Optional[str], exact_cfg: Optional[Mapping]):
    """Return (cfg, key), preferring a table entry tuned for the non-TMA projection kernel."""
    if exact_cfg is None:
        return None, None
    if dict(exact_cfg.get("k1", {})).get("impl", "ptr") != "tma":
        return exact_cfg, exact_key
    key = "%s|*" % cc
    row = table.get(key) if isinstance(table, Mapping) else None
    if isinstance(row, Mapping) and "k1" in row and "k3" in row and dict(row["k1"]).get("impl", "ptr") != "tma":
        from opt_core.kernels.fpf_trimul_v4 import table as _v4table

        if _v4table.admitted(row):
            return _v4table.row_cfg(row), key
    return exact_cfg, exact_key


def _refusal(reason: str, detail: str = "") -> RowpairRefused:
    """Build the error raised when the kernels cannot run in this process."""
    return RowpairRefused(
        "%s (%s) cannot run: %s; %sto disable it, use `--mode off` or set %s=torch."
        % (LEVER, KERNEL, reason, (detail + "; ") if detail else "", ENV_KERNELS)
    )


def resolve_cells(
    net: "SAFE.SafeNet",
    cc: str,
    explicit: Optional[Mapping],
    loader_cfg: Optional[Mapping],
    loader_key: Optional[str],
    table: Optional[Mapping],
    triton_mm: Optional[str] = None,
):
    """Return (cfg, key) from the explicit config, the tuning table, or safe settings."""
    if explicit is not None:
        return explicit, "explicit"
    cfg, key = pointer_row(table or {}, cc, loader_key, loader_cfg)
    if cfg is not None:
        return cfg, key
    if net.on:
        return SAFE.safe_row(SAFE_LEVER, cc)["settings"], "safe"
    try:
        settings = SAFE.safe_settings_of(SAFE_LEVER, cc)()
    except LookupError as e:
        raise _refusal("no tuned or safe kernel settings for compute capability %s" % cc, str(e)) from None
    net.engage("no_cell:rows", SAFE.where_word(cc, triton_mm))
    return settings, "safe"


class FusedTriMulFns(TriMulFns):
    """TriMulFns with fused-kernel hooks, falling back to the wrapped torch functions."""

    def __init__(
        self,
        weights: Mapping[str, Any],
        stock_fns: TriMulFns,
        *,
        eps: float = 1e-5,
        cells: Optional[Mapping] = None,
        ledger: Optional[Ledger] = None,
        stock_round: bool = True,
        min_tokens: Optional[int] = None,
    ):
        import torch

        w = {k: v for k, v in dict(weights).items() if v is not None}
        missing = [k for k in WEIGHT_KEYS if k not in w]
        unknown = [k for k in w if k not in WEIGHT_KEYS and k not in BIAS_KEYS]
        if missing or unknown:
            raise ValueError(
                "fused_trimul_fns: weights_missing=%s weights_unknown=%s (expected keys from "
                "opt_core.trimul_weights.WEIGHT_KEYS / BIAS_KEYS)"
                % ("+".join(missing) or "none", "+".join(sorted(unknown)) or "none")
            )
        C_h, C_z = int(w["w_ap"].shape[0]), int(w["w_ap"].shape[1])
        TriMulFns.__init__(self, stock_fns.proj, stock_fns.out, stock_fns.gate, C_h)
        if int(stock_fns.C_h) != C_h:
            raise ValueError("fused_trimul_fns: stock_fns.C_h=%d but w_ap is [%d, %d]" % (int(stock_fns.C_h), C_h, C_z))
        self.C_z = C_z
        self.eps = float(eps)
        self.stock_round = bool(stock_round)
        self.min_tokens = int(DEFAULT_MIN_TOKENS if min_tokens is None else min_tokens)
        self._min_tokens_given = min_tokens is not None
        self._floors = {}
        self._gate_n = None
        self.ledger = ledger if ledger is not None else LEDGER
        self.ledger.set("min_tokens", self.min_tokens)
        self._raw = w
        self._cells_arg = dict(cells) if cells is not None else None
        self._packs = {}
        self._decision = {}  # Cached `_resolve` or `_resolve_rows` results, keyed by (device, dtype).
        self._rows = {}
        self.facts = {}
        self.net = SAFE.SafeNet(SAFE_LEVER, refused=RowpairRefused)
        self.rows_net = SAFE.SafeNet(ROWS_SAFE_LEVER, refused=RowpairRefused)
        self._safe_cfgs = {}
        self._rows_safe = {}

    def _floor(self, z) -> int:
        """Return the minimum token count for the fused kernels on z's device."""
        if self._min_tokens_given or not z.is_cuda:
            return self.min_tokens
        dkey = str(z.device)
        f = self._floors.get(dkey)
        if f is None:
            R = _rows_face()
            cc = _cc(z.device)
            f = int(R.min_tokens(R.load_table(), cc, self.C_z, self.C_h, DEFAULT_MIN_TOKENS))
            self._floors[dkey] = f
            if f != DEFAULT_MIN_TOKENS:
                self.min_tokens = f
                self.ledger.set("min_tokens", f)
                self.ledger.set("min_tokens_source", "rows_table:%s" % R.cell_key(cc, self.C_z, self.C_h))
                self.facts["min_tokens_source"] = "rows_table:%s" % R.cell_key(cc, self.C_z, self.C_h)
        return f

    def _decide(self, z):
        """Return (projection config, output config, weights), or (None, None, reason) to fall back.

        Raises RowpairRefused when the kernels cannot run in this process.
        """
        import torch

        if os.environ.get(ENV_KERNELS, "fpf_v4").strip().lower() == "torch":
            return None, None, "env_torch"
        if self._gate_n is not None and self._gate_n < self._floor(z):
            return None, None, "below_gate"
        if not z.is_cuda:
            raise _refusal("the pair tensor is on %s, not a CUDA device" % z.device.type)
        if z.dtype not in (torch.bfloat16, torch.float32):
            return None, None, "dtype:%s" % str(z.dtype).replace("torch.", "")
        unit = rows_widths(self.C_z, self.C_h)
        if unit == "none":
            return None, None, "c=%d/%d" % (self.C_z, self.C_h)
        key = (str(z.device), str(z.dtype))
        d = self._decision.get(key)
        if d is None:
            d = self._resolve(z) if unit == "v4" else self._resolve_rows(z)
            self._decision[key] = d
        return d

    def _resolve_rows(self, z):
        """Compute the result of `_decide` for the fpf_trimul_rows kernels."""
        import torch

        try:
            import triton  # noqa: F401
        except Exception as e:  # noqa: BLE001
            raise _refusal("triton is not importable", repr(e)[:120]) from None
        R = _rows_face()
        cc = "%d.%d" % torch.cuda.get_device_capability(z.device)
        sel, k1a, k1b, k3, bdir = resolve_rows(cc, self.C_z, self.C_h)
        word = "%s:%s" % (sel.key or "-", sel.reason)
        self.facts["rows_table"] = word
        self.ledger.set("rows_table", word)
        if not sel.served:
            _log_once(
                "rows-decline:%s" % str(z.device),
                "DECLINE on %s: no tuned kernel configuration for C_z=%d C_h=%d (%s), falling back to PyTorch (c=%d/%d)"
                % (z.device, self.C_z, self.C_h, word, self.C_z, self.C_h),
            )
            return None, None, "c=%d/%d" % (self.C_z, self.C_h)
        try:
            K, _cells = _kernels()
            RK = _rows_kernels()
        except Exception as e:  # noqa: BLE001
            raise _refusal(
                "the fpf_trimul_rows / fpf_trimul_v4 kernels are not importable",
                "%s: %s" % (type(e).__name__, str(e)[:120]),
            ) from None
        try:
            RK.chunking(self.C_z)
            RK.chunking(self.C_h)
        except RK.RowsUnsupported as e:
            self.facts["rows_table"] = word + ":" + str(e)
            return None, None, "c=%d/%d" % (self.C_z, self.C_h)
        pack = self._pack(z.device, K)
        self._rows[str(z.device)] = {"key": sel.key, "k1b": k1b, "b_direct": bool(bdir), "reason": sel.reason}
        self.facts.update(
            unit="%s@%s" % (ROWS_UNIT, getattr(R, "__version__", "?")),
            cells="rows:%s" % sel.key,
            k1=_cell_key(k1a),
            k1b=_cell_key(k1b),
            k3=_cell_key(k3),
            k1_impl="rows:a+b" if bdir else "rows:a",
            kernel_copy="core",
        )
        if sel.reason != "served":
            self.facts["rows_admitted"] = sel.reason
        if self.rows_net.word():
            self.facts["settings"] = self.rows_net.word()
        for k, v in self.facts.items():
            self.ledger.set(k, v)
        self.ledger.impl = "%s@%s" % (ROWS_UNIT, getattr(R, "__version__", "?"))
        record_schedule(
            trimul_kernels="fpf_rows",
            trimul_cells_k1=_cell_key(k1a),
            trimul_cells_k1b=_cell_key(k1b),
            trimul_cells_k3=_cell_key(k3),
            trimul_b_direct=bool(bdir),
        )
        _log_once(
            "serve:%s" % str(z.device),
            "SERVE on %s: unit=%s key=%s (%s) k1=%s k1b=%s k3=%s b_direct=%s C_z=%d C_h=%d z=%s "
            "planes=bfloat16 residual_round=%s"
            % (
                z.device, ROWS_UNIT, sel.key, sel.reason, _cell_key(k1a), _cell_key(k1b), _cell_key(k3), bool(bdir),
                self.C_z, self.C_h, str(z.dtype).replace("torch.", ""), "stock" if self.stock_round else "fused",
            ),
        )
        return k1a, k3, pack

    def _resolve(self, z):
        import torch

        try:
            import triton  # noqa: F401
        except Exception as e:  # noqa: BLE001
            raise _refusal("triton is not importable", repr(e)[:120]) from None
        try:
            K, CELLS = _kernels()
        except Exception as e:  # noqa: BLE001
            raise _refusal(
                "the bundled fpf_trimul_v4 kernels are not importable", "%s: %s" % (type(e).__name__, str(e)[:120])
            ) from None
        cc = "%d.%d" % torch.cuda.get_device_capability(z.device)
        loader_cfg, loader_key, table = None, None, {}
        if self._cells_arg is None:
            loader_cfg = CELLS.cell_for(z.device)
            loader_key = (getattr(CELLS, "INFO", {}).get(str(z.device)) or {}).get("key") or "?"
            from opt_core.kernels.fpf_trimul_v4 import table as _v4table

            table = _v4table.load_table(getattr(CELLS, "TABLE_PATH", None))
        cfg, row_key = resolve_cells(
            self.net, cc, self._cells_arg, loader_cfg, loader_key, table, triton_mm=SAFE.triton_mm()
        )
        pack = self._pack(z.device, K)
        k1, k3 = self._tiles(K, cfg, pack)
        k1_impl = "pointer" if dict(cfg.get("k1", {})).get("impl", "ptr") != "tma" else "pointer(tma-row)"
        self.facts.update(cells=row_key, k1=_cell_key(k1), k3=_cell_key(k3), k1_impl=k1_impl, kernel_copy="core")
        if self.net.word():
            self.facts["settings"] = self.net.word()
        for k, v in self.facts.items():
            self.ledger.set(k, v)
        record_schedule(trimul_kernels="fpf_v4_rows", trimul_cells_k1=_cell_key(k1), trimul_cells_k3=_cell_key(k3))
        _log_once(
            "serve:%s" % str(z.device),
            "SERVE on %s: k1=%s (%s) k3=%s C_z=%d C_h=%d z=%s planes=bfloat16 residual_round=%s"
            % (
                z.device, _cell_key(k1), k1_impl, _cell_key(k3), self.C_z, self.C_h, str(z.dtype).replace("torch.", ""),
                "stock" if self.stock_round else "fused",
            ),
        )
        return k1, k3, pack

    def _pack(self, device, K):
        import torch

        key = str(device)
        p = self._packs.get(key)
        if p is not None:
            return p
        raw = {k: (v.detach().to(device) if hasattr(v, "detach") else v) for k, v in self._raw.items()}
        w = K.pack_generic(cdt=torch.bfloat16, **raw)
        D = int(w["D"])
        hb = bool(w["has_bias"])
        halves = {}
        for name, sl in (("a", slice(0, D)), ("b", slice(D, 2 * D))):
            h = {"wgT": w["wgT_in"][:, sl].contiguous(), "wpT": w["wpT_in"][:, sl].contiguous()}
            if hb:
                h["bg"], h["bp"] = w["bg_in"][sl].contiguous(), w["bp_in"][sl].contiguous()
            halves[name] = h
        w["halves"] = halves
        self._packs[key] = w
        return w

    def _tiles(self, K, cfg, pack):
        k1, k3 = K.resolve_cfg(cfg, self.C_z, self.C_h, bool(pack["has_bias"]))
        k1 = dict(k1)
        k3 = dict(k3)
        for c in (k1, k3):
            c.pop("impl", None)
        return k1, k3

    def _safe_tiles(self, cc: str, K, pack):
        if cc not in self._safe_cfgs:
            self._safe_cfgs[cc] = self._tiles(K, SAFE.safe_settings_of(SAFE_LEVER, cc)(), pack)
        return self._safe_cfgs[cc]

    def _launch(self, kind: str, launch, tuned: Mapping, cc: str, K, pack) -> None:
        """Launch the projection or output kernel, retrying with safe settings if the build fails."""
        idx = 0 if kind == "k1" else 1
        was_on = self.net.on

        def safe():
            try:
                return self._safe_tiles(cc, K, pack)[idx]
            except LookupError as e:
                raise _refusal(
                    "the tuned kernel settings failed to build and no safe settings exist for compute capability %s"
                    % cc,
                    str(e),
                ) from None

        self.net.run(launch, tuned, safe, where=SAFE.where_word(cc, SAFE.triton_mm()))
        if self.net.on and not was_on:
            k1s, k3s = self._safe_tiles(cc, K, pack)
            self.facts.update(settings=self.net.word(), k1=_cell_key(k1s), k3=_cell_key(k3s), cells="safe")
            for k, v in self.facts.items():
                self.ledger.set(k, v)
            record_schedule(
                trimul_cells_k1=_cell_key(k1s), trimul_cells_k3=_cell_key(k3s), trimul_settings=self.net.word()
            )

    def _rows_safe_tiles(self, cc: str):
        if cc not in self._rows_safe:
            R = _rows_face()
            row = R.safe_cells(R.load_table(), cc)
            self._rows_safe[cc] = (
                None if row is None else tuple({k: int(row[n][k]) for k in R.CELL_KEYS} for n in ("k1", "k3"))
            )
        if self._rows_safe[cc] is None:
            raise LookupError(
                "%s: no safe configuration for compute capability %s in %s" % (ROWS_SAFE_LEVER, cc, ROWS_UNIT)
            )
        return self._rows_safe[cc]

    def _launch_rows(self, kind: str, launch, tuned: Mapping, cc: str) -> None:
        """Like `_launch`, for the fpf_trimul_rows kernels and their safe configs."""
        idx = 0 if kind == "k1" else 1
        was_on = self.rows_net.on

        def safe():
            try:
                return self._rows_safe_tiles(cc)[idx]
            except LookupError as e:
                raise _refusal(
                    "the tuned %s configuration failed to build and no safe configuration exists "
                    "for compute capability %s" % (ROWS_UNIT, cc),
                    str(e),
                ) from None

        self.rows_net.run(launch, tuned, safe, where=SAFE.where_word(cc, SAFE.triton_mm()))
        if self.rows_net.on and not was_on:
            k1s, k3s = self._rows_safe_tiles(cc)
            self.facts.update(
                settings=self.rows_net.word(),
                k1=_cell_key(k1s),
                k1b=_cell_key(k1s),
                k3=_cell_key(k3s),
                cells="rows:safe",
            )
            for k, v in self.facts.items():
                self.ledger.set(k, v)
            record_schedule(
                trimul_cells_k1=_cell_key(k1s),
                trimul_cells_k1b=_cell_key(k1s),
                trimul_cells_k3=_cell_key(k3s),
                trimul_settings=self.rows_net.word(),
            )

    def _rows_cells(self, z, kind: str):
        cc = _cc(z.device)
        if self.rows_net.wide:
            k1s, k3s = self._rows_safe_tiles(cc)
            return k3s if kind == "k3" else k1s
        if kind == "k1b":
            return self._rows[str(z.device)]["k1b"]
        k1, k3, _pack = self._decision[(str(z.device), str(z.dtype))]
        return k1 if kind == "k1" else k3

    def _decline(self, reason: str) -> bool:
        self.ledger.fallback(reason)
        if "trimul_kernels" not in _sched():
            record_schedule(trimul_kernels="torch")
        record_schedule(trimul_kernels_fallback=reason)
        return False

    def operand_dtype(self, z_shard):
        """Return bf16 if this shard uses the fused kernels, else None.

        Also records the token count, which later hooks check against `min_tokens`.
        """
        import torch

        self._gate_n = int(z_shard.shape[-2])
        k1, _k3, _why = self._decide(z_shard)
        return torch.bfloat16 if k1 is not None else None

    def _served_by_rows(self, z) -> bool:
        return str(z.device) in self._rows

    def b_transposed(self, z_shard) -> bool:
        """Return whether to pass `proj_into` a transposed `dst` for the b projection."""
        k1, _k3, _why = self._decide(z_shard)
        if k1 is None or not self._served_by_rows(z_shard):
            return False
        return bool(self._rows[str(z_shard.device)]["b_direct"])

    def _trial(self, device):
        """Return a copy of this object with random weights."""
        trial = copy.copy(self)
        trial._raw, trial._packs, trial._decision = random_weights(self._raw, device), {}, {}
        return trial

    def _expected(self, z, gate: str, value: str, product=None):
        """Compute a gated projection of z, or of `product`, in float32 with the named weights."""
        import torch
        import torch.nn.functional as F

        w = {k: v.float() for k, v in self._raw.items()}

        def norm(x, name):
            return torch.layer_norm(x.float(), x.shape[-1:], w[name + "_w"], w[name + "_b"], self.eps)

        with torch.autocast("cuda", enabled=False):
            x = norm(z, "ln_in")
            y = x if product is None else norm(product, "ln_out")
            opened = F.linear(x, w["w_" + gate], w.get("b_" + gate)).sigmoid()
            return opened * F.linear(y, w["w_" + value], w.get("b_" + value))

    def _judge(self, kind, got, want, rounding=0.0) -> None:
        """Record whether a kernel's trial result is close to PyTorch's."""
        _PASSED[kind] = bool((got - want).norm() <= want.norm() / 20 + rounding)
        if not _PASSED[kind]:
            key = {"shape": "C%dH%d" % (self.C_z, self.C_h)}
            cell_census.record("trimul_rows", key, "named_fallback", "torch", refused=kind[0] + ":probe-failed")

    def proj_into(self, dst, z_block, mask_block, is_a: bool) -> bool:
        """Write the gated projection of LayerNorm(z_block) into dst.

        Shapes: z_block [rows, N, C_z], mask_block [rows, N], dst [C_h, rows, N] in bf16.
        """
        kind = "k1", is_a, z_block.device, z_block.dtype, self.C_z, self.C_h
        if kind not in _PASSED and z_block.numel() and self._decide(z_block)[0] is not None:
            trial, z = self._trial(z_block.device), _noise(z_block)
            ones = None if mask_block is None else mask_block.new_ones(z.shape[:2])
            if trial._proj_into(dst[:, : len(z)], z, ones, is_a):
                self._judge(kind, dst[:, 0].T, trial._expected(z[0], *(("ag", "ap") if is_a else ("bg", "bp"))))
        return _PASSED.get(kind, True) and self._proj_into(dst, z_block, mask_block, is_a)

    def _proj_into(self, dst, z_block, mask_block, is_a: bool) -> bool:
        import torch

        k1, _k3, pack = self._decide(z_block)
        if k1 is None:
            return self._decline(pack)
        rows, N, C = int(z_block.shape[0]), int(z_block.shape[1]), int(z_block.shape[2])
        if self._served_by_rows(z_block):
            return self._proj_into_rows(dst, z_block, mask_block, is_a, pack, rows, N, C)
        if (
            C != self.C_z
            or tuple(dst.shape) != (self.C_h, rows, N)
            or dst.stride(2) != 1
            or dst.stride(1) != N
            or dst.dtype != torch.bfloat16
        ):
            return self._decline("layout")
        if rows == 0:
            return True
        import triton

        K, _ = _kernels()
        zc = z_block if z_block.is_contiguous() else z_block.contiguous()
        hm = mask_block is not None
        m = mask_block.to(torch.float32).contiguous() if hm else zc
        h = pack["halves"]["a" if is_a else "b"]
        hb = bool(pack["has_bias"])
        bg = h["bg"] if hb else pack["ln_in_w"]
        bp = h["bp"] if hb else pack["ln_in_w"]

        def launch(c):
            grid = (triton.cdiv(N, int(c["BM"])), rows, 1)
            K._k1c[grid](
                zc, pack["ln_in_w"], pack["ln_in_b"], h["wgT"], h["wpT"], bg, bp, m, dst,
                N, N, dst.stride(0), self.eps, rows * N, 0, 0,
                C=C,
                D2=self.C_h,
                BM=int(c["BM"]),
                BN=min(int(c["BN"]), self.C_h),
                HAS_MASK=hm,
                HAS_BIAS=hb,
                IN_F32=(zc.dtype == torch.float32),
                num_warps=int(c["num_warps"]),
                num_stages=int(c["num_stages"]),
            )

        self._launch("k1", launch, k1, _cc(z_block.device), K, pack)
        _COUNTS["k1"] += 1
        self.ledger.serve("k1")
        record_schedule(trimul_k1_launches=_COUNTS["k1"])
        return True

    def _proj_into_rows(self, dst, z_block, mask_block, is_a: bool, pack, rows: int, N: int, C: int) -> bool:
        import torch

        if C != self.C_z:
            return self._decline("layout")
        RK = _rows_kernels()
        try:
            layout = RK.k1_layout(dst, rows, N, self.C_h)
        except RK.RowsUnsupported:
            return self._decline("layout")
        if z_block.dtype not in RK.IO_DTYPES or z_block.stride(2) != 1:
            return self._decline("layout")
        if rows == 0 or N == 0:
            return True
        m = mask_block
        if m is not None and (m.dtype not in RK.MASK_DTYPES or tuple(m.shape) != (rows, N)):
            m = m.to(torch.float32).reshape(rows, N)
        h = pack["halves"]["a" if is_a else "b"]
        hb = bool(pack["has_bias"])
        kind = "k1" if layout == RK.LAYOUT_A else "k1b"
        cell = self._rows_cells(z_block, kind)

        def launch(c):
            RK.launch_k1(z_block, m, dst, ln_w=pack["ln_in_w"], ln_b=pack["ln_in_b"], wgT=h["wgT"], wpT=h["wpT"], bg=h.get("bg"), bp=h.get("bp"),
                         has_bias=hb, cell=c, eps=self.eps)

        self._launch_rows("k1", launch, cell, _cc(z_block.device))
        _COUNTS["k1"] += 1
        self.ledger.serve(kind)
        record_schedule(trimul_k1_launches=_COUNTS["k1"])
        return True

    def _tile_epilogue_rows(self, T, z_block, add: bool, pack, rows: int, w: int, C: int) -> bool:
        import torch

        RK = _rows_kernels()
        if (
            C != self.C_z
            or tuple(T.shape) != (self.C_h, rows, w)
            or T.dtype != torch.bfloat16
            or (w > 1 and T.stride(2) != 1)
            or z_block.dtype not in RK.IO_DTYPES
            or z_block.stride(2) != 1
            or (w > 1 and z_block.stride(1) != C)
        ):
            return self._decline("layout")
        if rows == 0 or w == 0:
            return True
        hb = bool(pack["has_bias"])
        cell = self._rows_cells(z_block, "k3")

        def launch(c):  # A build failure leaves z_block unchanged for the retry.
            RK.launch_k3(T, z_block, z_block, ln_out_w=pack["ln_out_w"], ln_out_b=pack["ln_out_b"], ln_in_w=pack["ln_in_w"], ln_in_b=pack["ln_in_b"],
                         wz=pack["wz"], wg_out=pack["wg_out"], bo=pack.get("b_o"), bg=pack.get("b_og"), has_bias=hb, cell=c, residual=bool(add),
                         stock_round=self.stock_round, eps=self.eps)

        self._launch_rows("k3", launch, cell, _cc(z_block.device))
        _COUNTS["k3"] += 1
        self.ledger.serve("k3")
        record_schedule(trimul_k3_launches=_COUNTS["k3"])
        return True

    def tile_epilogue(self, T, z_block, add: bool) -> bool:
        """Write the gated output projection of T into z_block, adding it if `add`.

        Shapes: T [C_h, rows, w], z_block [rows, w, C_z].
        """
        import torch

        kind = "k3", add, z_block.device, z_block.dtype, self.C_z, self.C_h
        if kind not in _PASSED and T.numel() and T.dtype == torch.bfloat16 and self._decide(z_block)[0] is not None:
            trial, z = self._trial(z_block.device), _noise(z_block)
            product = _noise(T.transpose(0, 1)).transpose(0, 1).contiguous()
            want, added = trial._expected(z[0], "og", "o", product[:, 0].T), z[0].float() * bool(add)
            if trial._tile_epilogue(product, z, add):
                self._judge(kind, z[0] - added, want, added.norm() / 128)  # The sum with z is rounded to bf16.
        return _PASSED.get(kind, True) and self._tile_epilogue(T, z_block, add)

    def _tile_epilogue(self, T, z_block, add: bool) -> bool:
        import torch

        _k1, k3, pack = self._decide(z_block)
        if k3 is None:
            return self._decline(pack)
        rows, w, C = int(z_block.shape[0]), int(z_block.shape[1]), int(z_block.shape[2])
        if self._served_by_rows(z_block):
            return self._tile_epilogue_rows(T, z_block, add, pack, rows, w, C)
        if (
            C != self.C_z
            or tuple(T.shape) != (self.C_h, rows, w)
            or T.stride(2) != 1
            or T.dtype != torch.bfloat16
            or z_block.stride(2) != 1
        ):
            return self._decline("layout")
        if rows == 0 or w == 0:
            return True
        import triton

        K, _ = _kernels()
        # z_block may be a column slice, but the kernel needs it contiguous.
        zs = z_block if z_block.is_contiguous() else z_block.contiguous()
        hb = bool(pack["has_bias"])
        bo = pack["b_o"] if hb else pack["ln_in_w"]
        bg = pack["b_og"] if hb else pack["ln_in_w"]

        def launch(c):  # A build failure leaves `zs` unchanged for the retry.
            grid = (triton.cdiv(w, int(c["BM"])), rows, 1)
            K._k3c[grid](
                T, zs, pack["ln_out_w"], pack["ln_out_b"], pack["ln_in_w"], pack["ln_in_b"], pack["wz"], pack["wg_out"],
                bo, bg, zs, w, T.stride(1), T.stride(0), self.eps, rows * w,
                C=C,
                CH=self.C_h,
                BM=int(c["BM"]),
                BN=min(int(c["BN"]), C),
                RESIDUAL=bool(add),
                STOCK_ROUND=self.stock_round,
                HAS_BIAS=hb,
                IN_F32=(zs.dtype == torch.float32),
                num_warps=int(c["num_warps"]),
                num_stages=int(c["num_stages"]),
            )

        self._launch("k3", launch, k3, _cc(z_block.device), K, pack)
        if zs.data_ptr() != z_block.data_ptr():
            z_block.copy_(zs)
        _COUNTS["k3"] += 1
        self.ledger.serve("k3")
        record_schedule(trimul_k3_launches=_COUNTS["k3"])
        return True


def _sched() -> dict:
    from .evidence import schedule

    return schedule()


def fused_trimul_fns(
    weights: Mapping[str, Any],
    stock_fns: TriMulFns,
    *,
    eps: float = 1e-5,
    cells: Optional[Mapping] = None,
    ledger: Optional[Ledger] = None,
    stock_round: bool = True,
    min_tokens: Optional[int] = None,
) -> FusedTriMulFns:
    """Return the fused TriMulFns for `trimul_update_`."""
    return FusedTriMulFns(
        weights, stock_fns, eps=eps, cells=cells, ledger=ledger, stock_round=stock_round, min_tokens=min_tokens
    )


def emit_line(tag: str, ledger: Optional[Ledger] = None, **evidence) -> str:
    from ...report import emit

    L = ledger if ledger is not None else LEDGER
    if L.impl in (None, KERNEL):
        ver = getattr(UNIT, "__version__", None)
        L.impl = "%s@%s" % (KERNEL, ver) if ver else KERNEL
    return emit(L.line(tag, **evidence))


def describe(ledger: Optional[Ledger] = None) -> dict:
    L = ledger if ledger is not None else LEDGER
    d = dict(L.fields())
    d.update(k1_launches=_COUNTS["k1"], k3_launches=_COUNTS["k3"])
    try:
        d["rows_unit"] = _rows_face().describe()
    except Exception as e:  # noqa: BLE001  # Record the error instead of raising.
        d["rows_unit"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:120])}
    return d
