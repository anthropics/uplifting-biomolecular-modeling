"""Bind the kit's kernel optimizations to the Pallas dispatcher in opt_core.

Calls with no matching kernel here run upstream's code. Importing this module does not import JAX,
so it loads on machines without a GPU.
"""

from __future__ import annotations

import collections
import hashlib
import importlib
import os
from typing import Any, Dict, Optional, Tuple

from opt_core import gates

PROVIDER = "opt_core.kernels.pallas"
TIER_WORD = "fast"
MAIN_TOKENS = 512  # Token count used to select the kernel for the main shape at install.
CELL_FALLBACK = "cell_"


class ProviderRefusal(RuntimeError):
    """Raised when a kernel can't be selected or imported."""

    def __init__(self, text: str, kind: Optional[str] = None):
        super().__init__(text)
        self.kind = kind


class Binding:
    """Track the kernels an optimization can use and which ones were selected."""

    def __init__(
        self,
        lever: str,
        op: str,
        word: str,
        rows: Dict[str, str],
        main: Dict[str, Any],
        direction: str = "fwdbwd",
        dtype: str = "bf16",
    ):
        self.lever, self.op, self.word, self.rows, self.main, self.direction, self.dtype = (
            lever,
            op,
            word,
            dict(rows),
            dict(main),
            direction,
            dtype,
        )
        self.reset()

    def reset(self) -> None:
        self.admitted: Optional[Any] = None
        self.stack: Optional[Tuple[str, Optional[str]]] = None
        self.cells: Dict[Tuple, Tuple[str, Dict[str, Any], Optional[str]]] = {}
        self.tier: Dict[Tuple, Tuple[str, Optional[str]]] = {}
        self.served: collections.Counter = collections.Counter()
        self.modules: Dict[str, Any] = {}
        self.notes: Dict[str, str] = {}
        self._noted: Dict[str, int] = {}


# Each entry's last argument is the op's main shape in AlphaFold-Multimer.
BINDINGS: Dict[str, Binding] = {
    "trimul": Binding(
        "trimul",
        "trimul",
        TIER_WORD,
        {"cd_trimul": "opt_core.kernels.pallas.cd_trimul.trimul_pallas"},
        dict(form="af2", unit="pair", c=128, c_hidden=128, equation="outgoing"),
    ),
    "triatt": Binding(
        "triatt",
        "attn",
        TIER_WORD,
        {"cd_triatt": "opt_core.kernels.pallas_triatt.triatt_attn"},
        dict(kind="tri", heads=4, head_dim=32),
    ),
    "ln": Binding(
        "ln", "ln", TIER_WORD, {"cd_ln": "opt_core.kernels.pallas.cd_layers.layers_ln"}, dict(unit="pair", c=128)
    ),
    "opm_fold": Binding(
        "opm_fold",
        "opm",
        TIER_WORD,
        {"cd_opm": "opt_core.kernels.pallas.cd_layers.layers_opm"},
        dict(form="af2", c_m=256, c=32, f=128, n_seq=2),
    ),
    "transition": Binding(
        "transition",
        "transition",
        TIER_WORD,
        {"cd_transition": "opt_core.kernels.pallas.cd_layers.layers_transition"},
        dict(form="af2", activation="relu", c=128, factor=4),
    ),
}


def provider():
    return importlib.import_module(PROVIDER)


def core_version() -> str:
    try:
        return str(importlib.import_module("opt_core").__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def provider_word() -> str:
    return f"{PROVIDER}@{core_version()}"


def stack() -> Tuple[str, Optional[str]]:
    """Return (JAX version 'X.Y', compute capability or None) for this process."""
    try:
        import jax  # noqa: WPS433

        line = ".".join(str(jax.__version__).split(".")[:2])
    except Exception:  # noqa: BLE001
        return "unknown", None
    try:
        cc = str(getattr(jax.devices()[0], "compute_capability", None) or "")
    except Exception:  # noqa: BLE001
        cc = ""
    return line, (cc or None)


def require_products(lever: str) -> None:
    """Raise an error if this jaxlib cannot compile the kernels' matmuls for this GPU."""
    if stack()[1] == "10.3" and gates.version_tuple(gates.dist_version("jaxlib")) < (0, 6, 2):
        raise ProviderRefusal(f"{lever}: its kernel needs jax 0.6.2 or later on a B300")


def module_sha8(mod) -> str:
    name = mod.__name__.rsplit(".", 1)[-1]
    try:
        with open(mod.__file__, "rb") as fh:
            return f"{name}@{hashlib.sha256(fh.read()).hexdigest()[:8]}"
    except (OSError, AttributeError, TypeError):
        return f"{name}@unknown"


def row_file(lever: str, row: Optional[str] = None) -> Optional[str]:
    """Return a kernel module's source path without importing it."""
    import importlib.util  # noqa: WPS433

    b = BINDINGS[lever]
    row = row or bound_row(lever)
    try:
        spec = importlib.util.find_spec(b.rows[row])
    except Exception:  # noqa: BLE001
        return None
    return getattr(spec, "origin", None) if spec is not None else None


def bound_row(lever: str) -> str:
    b = BINDINGS[lever]
    if b.admitted is not None and getattr(b.admitted, "row", None) in b.rows:
        return b.admitted.row
    return b.word if b.word in b.rows else next(iter(b.rows))


def kernel_word(lever: str, row: Optional[str] = None) -> str:
    b = BINDINGS[lever]
    row = row or bound_row(lever)
    name = b.rows[row].rsplit(".", 1)[-1]
    f = row_file(lever, row)
    if not f:
        return f"{name}@unknown"
    try:
        with open(f, "rb") as fh:
            return f"{name}@{hashlib.sha256(fh.read()).hexdigest()[:8]}"
    except OSError:
        return f"{name}@unknown"


def row_module(b: Binding, row: str):
    if row not in b.rows:
        raise ProviderRefusal(
            f"lever {b.lever}: row {row!r} is not one this adapter binds ({'|'.join(b.rows)})", kind="row_unbindable"
        )
    if row not in b.modules:
        path = b.rows[row]
        try:
            b.modules[row] = importlib.import_module(path)
        except Exception as e:  # noqa: BLE001
            raise ProviderRefusal(
                f"{b.lever}: could not import its kernel {path} ({type(e).__name__}: {e})", kind=f"import:{path}"
            ) from None
    return b.modules[row]


def admit(lever: str):
    """Select and import the kernel for the model's main shape at install."""
    b = BINDINGS[lever]
    P = provider()
    line, cc = stack()
    b.stack = (line, cc)
    if b.op in ("trimul", "attn", "transition"):
        require_products(lever)
    fam = P.family(b.op, **b.main)
    try:
        sel = P.select(line, cc, b.dtype, b.op, fam, MAIN_TOKENS, b.direction, word=b.word, prefer=tuple(b.rows))
    except (P.Refusal, ValueError) as e:
        raise ProviderRefusal(
            f"{lever}: no {b.word!r} kernel is available for {fam} with jax {line} and compute capability {cc}: {e}",
            kind=getattr(e, "kind", None) or type(e).__name__,
        ) from None
    if sel.row not in b.rows:
        raise ProviderRefusal(
            (
                f"{lever}: no faster kernel is available for jax {line} on this GPU, or MODEL_OPT_LEVERS_OFF turns it "
                f"off (selected: {sel.row!r})"
            ).strip(),
            kind="row_unbindable",
        )
    b.admitted = sel
    if sel.note:
        b.notes["admit"] = str(sel.note)
    return row_module(b, sel.row)


def _bucket(n: int) -> int:
    """Map a token count to a size bucket for caching selections."""
    for edge in (200, 400, 500, 800, 1200):
        if n <= edge:
            return edge
    return 1 << 20


def _nearest_depth(P, op: str, prefix: str, s: int) -> int:
    depths = []
    for f in P.families(op):
        if f.startswith(prefix):
            tail = f[len(prefix) :]
            try:
                depths.append(int(tail.split("_")[0]))
            except ValueError:
                continue
    if not depths:
        return s
    above = sorted(d for d in depths if d >= s)
    return above[0] if above else max(depths)


def family_word(lever: str, **shape) -> str:
    b = BINDINGS[lever]
    P = provider()
    if b.op == "opm":
        s = int(shape.get("n_seq", 1))
        shape = dict(
            shape,
            n_seq=_nearest_depth(
                P,
                "opm",
                "%s_opm_cm%d_c%d_f%d_S"
                % (shape.get("form", "af2"), int(shape["c_m"]), int(shape["c"]), int(shape["f"])),
                s,
            ),
        )
    elif b.op == "attn" and shape.get("kind") == "msarow":
        s = int(shape.get("n_seq", 1))
        shape = dict(shape, n_seq=_nearest_depth(P, "attn", "msarow_s", s))
    elif b.op == "ln" and shape.get("unit") == "msa":
        s = int(shape.get("n_seq", 1))
        shape = dict(shape, n_seq=_nearest_depth(P, "ln", "msa_c%d_s" % int(shape["c"]), s))
    return P.family(b.op, **shape)


def _cell(
    lever: str, n_tokens: int, dtype: str, direction: Optional[str], count: int, **shape
) -> Tuple[str, Dict[str, Any]]:
    b = BINDINGS[lever]
    P = provider()
    if b.stack is None:
        b.stack = stack()
    line, cc = b.stack
    d = direction or b.direction
    try:
        fam = family_word(lever, **shape)
    except Exception:  # noqa: BLE001
        fam = "_".join(f"{k}{v}" for k, v in sorted(shape.items()))
    key = (fam, dtype, _bucket(int(n_tokens)), d)
    if key not in b.cells:
        n = min(int(n_tokens), key[2])
        try:
            sel = P.select(line, cc, dtype, b.op, fam, n, d, word=b.word, prefer=tuple(b.rows))
            b.cells[key] = (sel.arm, dict(sel.config or {}), sel.cell_key)
        except Exception as e:  # noqa: BLE001
            b.cells[key] = (f"refused_{getattr(e, 'kind', None) or type(e).__name__}", {}, None)
            b.notes.setdefault(f"refused:{fam}/{d}", str(e)[:300])
        try:
            # Unlike `select`, `_select` doesn't add this lookup to opt_core's statistics.
            look = getattr(P, "_select", P.select)
            t = look(line, cc, dtype, b.op, fam, n, d, word=TIER_WORD, prefer=tuple(b.rows))
            b.tier[key] = (t.arm, t.cell_key)
        except Exception as e:  # noqa: BLE001
            b.tier[key] = (f"refused_{getattr(e, 'kind', None) or type(e).__name__}", None)
    arm, cfg, _cell_key = b.cells[key]
    b.served[arm] += int(count)
    return arm, dict(cfg)


def resolve(lever: str, n_tokens: int, dtype: str = "bf16", direction: Optional[str] = None, **shape):
    """Return (kernel module or None, config) for one traced call.

    None means the caller should run upstream's code.
    """
    b = BINDINGS[lever]
    arm, cfg = _cell(lever, n_tokens, dtype, direction, 1, **shape)
    row = arm.split("@", 1)[0].split(":", 1)[0]
    if row in b.rows:
        return row_module(b, row), cfg
    return None, {}


def note_cells(lever: str, shapes: Dict[str, int], dtype: str = "bf16") -> None:
    """Record which kernel the dispatcher would select for each traced attention shape.

    `shapes` maps keys like `B<b>xH<h>xS<s>xD<d>` to call counts.
    """
    import re  # noqa: WPS433

    b = BINDINGS[lever]
    seen: Dict[str, int] = getattr(b, "_noted", {})
    for key, n in sorted(shapes.items()):
        done = int(seen.get(key, 0))
        if int(n) <= done:
            continue
        m = re.match(r"B(\d+)xH(\d+)xS(\d+)xD(\d+)", str(key))
        if not m:
            continue
        B, H, S, D = (int(x) for x in m.groups())
        if D <= 8:
            shape = dict(kind="extramsa_slab512", heads=H, head_dim=D, n_seq=B)
        elif D == 16:
            shape = dict(kind="tmpl", heads=H, head_dim=D)
        elif B != S:
            shape = dict(kind="msarow", heads=H, head_dim=D, n_seq=B)
        else:
            shape = dict(kind="tri", heads=H, head_dim=D)
        _cell(lever, S, dtype, None, int(n) - done, **shape)
        seen[key] = int(n)
    b._noted = seen


def fallback_word(lever: str, n_tokens: int, dtype: str = "bf16", direction: Optional[str] = None, **shape) -> str:
    b = BINDINGS[lever]
    try:
        fam = family_word(lever, **shape)
    except Exception:  # noqa: BLE001
        fam = "_".join(f"{k}{v}" for k, v in sorted(shape.items()))
    arm = b.cells.get((fam, dtype, _bucket(int(n_tokens)), direction or b.direction), ("unknown", {}, None))[0]
    return f"{CELL_FALLBACK}{arm}"


def _census(counter) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(counter.items())) or "none"


def facts(lever: str) -> Dict[str, str]:
    """Return a summary of the binding's kernel selections for logging."""
    b = BINDINGS[lever]
    tier = collections.Counter(arm for arm, _ in b.tier.values())
    unc = sorted({f"{k[0]}/{k[3]}" for k, (arm, cell) in b.tier.items() if cell is None})
    out = {
        "provider": provider_word(),
        "word": b.word,
        "row": _census(b.served) if b.served else (b.admitted.row if b.admitted is not None else "none"),
        "tier": _census(tier),
    }
    if unc:
        out["uncovered"] = f"{len(unc)}:" + ",".join(unc)
    if "census_error" in b.notes:
        out["census_error"] = b.notes["census_error"].split(":", 1)[0]
    return out


def report(lever: str) -> Dict[str, Any]:
    b = BINDINGS[lever]
    return {
        "provider": provider_word(),
        "word": b.word,
        "stack": b.stack,
        "admitted": (b.admitted.as_dict() if hasattr(b.admitted, "as_dict") else None),
        "cells": {"|".join(str(x) for x in k): {"arm": v[0], "config": v[1], "cell": v[2]} for k, v in b.cells.items()},
        "tier": {"|".join(str(x) for x in k): {"arm": v[0], "cell": v[1]} for k, v in b.tier.items()},
        "served": dict(b.served),
        "notes": dict(b.notes),
    }


def reset_for_tests() -> None:
    for b in BINDINGS.values():
        b.reset()
