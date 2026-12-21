# Parts are from ColabDesign's af/design.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): can keep the recycled features on the
# device.
"""Keep AlphaFold recycle features on the device between ColabDesign design steps.

Upstream remakes float64 zeros in `_recycle` (design.py:162-181) and copies `prev` to the host in
`run` (design.py:97-106). This optimization replaces `_af_design._recycle` and `_af_design.run` with
the same code except that, unless device memory is short, the zeros are cached on the device and, in
single-model steps, `prev` stays there. Leaves of `aux["prev"]` are then `jax.Array`s, not
NumPy arrays.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np

from opt_core import report as _core_report

from .names import TAG
from .lowercache import _say_once
from .report import status

LEVER = "hoist_prev"
IMPL = "hoist_prev@kit"
NUMERICS = "exact"
# SHA-256 of the pinned bodies (colabdesign 1.1.3 @ e31a56fe, colabdesign/af/design.py) this module
# re-states (`_recycle`, `run`) or relies on (`_single`).
PINNED = {
    "_recycle": "097e396fafa0370870be9f96b905e0701449b369fbd40274508bc9e1ba963462",
    "run": "35952f7f70dab2df9ea44aff67d803cbd2bfb4fa811585b97fd4f28d5f802ea9",
    "_single": "7a39f289c90693fc60b04b94c9f19625f2700b9b05a8e4a90df222149be1acce",
}


class HoistPrevError(RuntimeError):
    """Raised when colabdesign.af.design does not match the pinned source."""

    cannot_run = True


REFUSALS = (HoistPrevError,)


def body_source(src: str, name: str) -> str:
    import ast

    lines = src.splitlines()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return "\n".join(lines[node.lineno - 1 : node.end_lineno])
    raise KeyError(name)


def require_pinned(module) -> Dict[str, str]:
    import hashlib

    path = getattr(module, "__file__", None)
    try:
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
    except (TypeError, OSError) as e:
        raise HoistPrevError(
            f"hoist_prev: cannot read the source of {getattr(module, '__name__', module)!r} ({e}). This optimization "
            "needs the unmodified design loop of ColabDesign 1.1.3"
        ) from None
    got = {}
    for name, digest in PINNED.items():
        try:
            got[name] = hashlib.sha256(body_source(src, name).encode()).hexdigest()
        except KeyError:
            raise HoistPrevError(
                f"hoist_prev: {path} does not define `{name}`. This optimization needs the unmodified design "
                "loop of ColabDesign 1.1.3"
            ) from None
        if got[name] != digest:
            raise HoistPrevError(
                f"hoist_prev: `{name}` in {path} has changed (sha256 {got[name][:12]}, expected {digest[:12]}). This "
                "optimization needs the unmodified design loop of ColabDesign 1.1.3"
            )
    return got


_STOCK: Dict[str, object] = {}
MARKER = "_colabdesign_opt_hoist_prev"
PATCHED = ("_recycle", "run")
# Locations of the upstream bodies re-stated below (colabdesign 1.1.3 @ e31a56fe, stock/PINS.json).
STOCK_SOURCE = {"_recycle": "colabdesign/af/design.py:147-206", "run": "colabdesign/af/design.py:80-133"}
_CENSUS: Dict[str, int] = {
    "zero_builds": 0,
    "zero_inits": 0,
    "device_prev_steps": 0,
    "multi_model_stock_path": 0,
    "run_calls": 0,
}
_ZEROS: Dict[Tuple, dict] = {}
_LINES: list = []


class _AllPrev(dict):
    """Expose the last recycle's device arrays with a leading model axis of size one."""

    def __getitem__(self, k):
        return dict.__getitem__(self, k)[None]

    def get(self, k, default=None):
        return self[k] if k in self else default

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def values(self):
        return [self[k] for k in self.keys()]

    def _raw(self) -> dict:
        return {k: dict.__getitem__(self, k) for k in self.keys()}

    def __iter__(self):  # Needed so that dict(self) goes through __getitem__.
        return iter(self.keys())

    def __reduce__(self):  # Keeps BindCraft's save_trajectory_pickle files readable without this package or jax.
        return (dict, ({k: np.stack([v]) for k, v in self._raw().items()},))

    def __repr__(self):
        return f"_AllPrev({self._raw()!r})"


def _prev_dtype():
    """Return the dtype that jit gives upstream's float64 zeros, float32 unless x64 is on."""
    import jax

    return jax.dtypes.canonicalize_dtype(np.float64)


def _too_large(prev: dict) -> bool:
    """Return whether device-resident features could exhaust device memory."""
    import jax

    stats, size = jax.local_devices()[0].memory_stats() or {}, getattr(prev.get("prev_pair"), "size", 0)
    limit = stats.get("bytes_limit") or np.inf
    spare = limit - stats.get("peak_bytes_in_use", 0)
    # This optimization needs up to five extra float32 arrays the size of `prev_pair`.
    if too_large := size > min(limit / 256, spare / 24):
        _ZEROS.clear()
    return too_large


def zero_prev(L: int, use_dgram: bool) -> dict:
    """Return cached first-recycle zeros on the device.

    The cache is rebuilt if ColabDesign's clear_mem() has deleted its arrays.
    """
    import jax
    import jax.numpy as jnp

    dt = _prev_dtype()
    dev = jax.devices()[0]
    key = (int(L), np.dtype(dt).name, bool(use_dgram), str(dev))
    z = _ZEROS.get(key)
    if z is not None and any(x.is_deleted() for x in z.values()):
        z = None
    if z is None:
        _ZEROS.clear()  # Otherwise the zeros of every earlier length would stay on the device.
        z = {
            'prev_msa_first_row': jnp.zeros([L, 256], dt),
            'prev_pair': jnp.zeros([L, L, 128], dt),
            'prev_pos': jnp.zeros([L, 37, 3], dt),
        }
        if use_dgram:
            z['prev_dgram'] = jnp.zeros([L, L, 64], dt)
        if not _too_large(z):
            _ZEROS[key] = z
        _CENSUS["zero_builds"] += 1
    return z


_CANON: dict = {}


def canonical_zeros(tree):
    """Replace -0.0 with +0.0, as upstream's NumPy mean over a single model does.

    Uses `where` rather than adding zero, which XLA could fold away.
    """
    import jax
    import jax.numpy as jnp

    fn = _CANON.get("fn")
    if fn is None:

        def _canon(t):
            # Compare bits, since x == 0 also matches subnormals on CPU.
            bits = lambda x: x.view(f"uint{8 * x.dtype.itemsize}")
            return jax.tree_util.tree_map(
                lambda x: jnp.where(bits(x) == bits(np.array(-0.0, x.dtype)), jnp.zeros((), x.dtype), x)
                if jnp.issubdtype(x.dtype, jnp.floating)
                else x,
                t,
            )

        fn = _CANON["fn"] = jax.jit(_canon)
    return fn(tree)


def census() -> dict:
    return dict(_CENSUS)


def line(source: str) -> str:
    return _core_report.lever_line(
        TAG,
        LEVER,
        "on",
        ("patched", ",".join(PATCHED)),
        *census().items(),
        impl=IMPL,
        origin="kit",
        source=source,
        pid=os.getpid(),
    )


def _exit_line() -> None:
    try:
        status(line("exit"))
    except Exception:  # noqa: BLE001
        pass


def install() -> dict:
    """Patch `_af_design._recycle` and `_af_design.run` in place. Idempotent."""
    import atexit
    import jax
    from colabdesign.af.design import _af_design
    from colabdesign.shared.utils import to_float, to_list

    if getattr(getattr(_af_design, "_recycle", None), MARKER, False):
        return {"impl": IMPL, "patched": list(PATCHED), "already": True}
    import sys

    require_pinned(sys.modules["colabdesign.af.design"])

    def _recycle(self, model_params, num_recycles=None, backprop=True):
        """Run the recycling passes with device-resident initial zeros.

        Repeats upstream's code (design.py:147-206).
        """
        a = self._args
        mode = a["recycle_mode"]
        if num_recycles is None:
            num_recycles = self.opt["num_recycles"]

        if mode in ["backprop", "add_prev"]:
            aux = self._single(model_params, backprop)
        else:
            L = self._inputs["residue_index"].shape[0]
            if "prev" not in self._inputs or a["clear_prev"]:
                # Copy the cached dict so that setting `prev_pos` below doesn't alter the shared zeros.
                prev = dict(zero_prev(L, a["use_dgram"]))
                _CENSUS["zero_inits"] += 1
                if a["use_initial_guess"] and "batch" in self._inputs:
                    prev["prev_pos"] = self._inputs["batch"]["all_atom_positions"]
                if a["use_initial_atom_pos"]:
                    if "batch" in self._inputs:
                        self._inputs["initial_atom_pos"] = self._inputs["batch"]["all_atom_positions"]
                    else:
                        self._inputs["initial_atom_pos"] = np.zeros([L, 37, 3])
            # As in upstream, `prev` is unbound if `_inputs["prev"]` exists and `clear_prev` is off.
            self._inputs["prev"] = prev  # noqa: F821
            del prev
            cycles = (num_recycles + 1)
            mask = [0] * cycles
            if mode == "sample":
                mask[np.random.randint(0, cycles)] = 1
            if mode == "average":
                mask = [1 / cycles] * cycles
            if mode == "last":    mask[-1] = 1
            if mode == "first":   mask[0] = 1
            grad = []
            for m in mask:
                if m == 0:
                    aux = self._single(model_params, backprop=False)
                else:
                    aux = self._single(model_params, backprop)
                    grad.append(jax.tree_util.tree_map(lambda x: x * m, aux["grad"]))
                self._inputs["prev"] = aux["prev"]
                if a["use_initial_atom_pos"]:
                    self._inputs["initial_atom_pos"] = aux["prev"]["prev_pos"]
            aux["grad"] = jax.tree_util.tree_map(lambda *x: np.stack(x).sum(0), *grad)

        aux["num_recycles"] = num_recycles
        return aux

    def run(self, num_recycles=None, num_models=None, sample_models=None, models=None,
            backprop=True, callback=None, model_nums=None, return_aux=False):
        """Run the models to get outputs, losses and gradients.

        Repeats upstream's code (design.py:80-133).
        """
        _CENSUS["run_calls"] += 1
        for fn in self._callbacks["design"]["pre"]:
            fn(self)

        if model_nums is None:
            model_nums = self._get_model_nums(num_models, sample_models, models)
        assert len(model_nums) > 0, "ERROR: no model params defined"

        auxs = []
        for n in model_nums:
            p = self._model_params[n]
            auxs.append(self._recycle(p, num_recycles=num_recycles, backprop=backprop))

        hoisted = None
        if len(auxs) == 1 and isinstance(auxs[0].get("prev"), dict):
            hoisted = None if _too_large(auxs[0]["prev"]) else auxs[0].pop("prev")
            if hoisted is None:
                _say_once("WARNING: GPU memory is short, so recycled features go through host memory, which is slower")
            _CENSUS["device_prev_steps"] += 1
        elif any("prev" in x for x in auxs):
            _CENSUS["multi_model_stock_path"] += 1
        auxs = jax.tree_util.tree_map(lambda *x: np.stack(x), *auxs)

        def avg_or_first(x):
            if np.issubdtype(x.dtype, np.integer): return x[0]
            else: return x.mean(0)

        self.aux = jax.tree_util.tree_map(avg_or_first, auxs)
        self.aux["atom_positions"] = auxs["atom_positions"][0]
        self.aux["all"] = auxs
        if hoisted is not None:
            self.aux["prev"] = canonical_zeros(hoisted)
            self.aux["all"]["prev"] = _AllPrev(hoisted)  # Keep -0.0 here to match upstream's np.stack over one model.

        for fn in self._callbacks["design"]["post"] + to_list(callback):
            fn(self)

        self.aux["log"] = {**self.aux["losses"]}
        self.aux["log"]["plddt"] = 1 - self.aux["log"]["plddt"]
        for k in ["loss", "i_ptm", "ptm"]:
            self.aux["log"][k] = self.aux[k]
        for k in ["hard", "soft", "temp"]:
            self.aux["log"][k] = self.opt[k]

        if self.protocol in ["fixbb", "partial"] or (self.protocol == "binder" and self._args["redesign"]):
            if self.protocol == "partial":
                aatype = self.aux["aatype"][..., self.opt["pos"]]
            else:
                aatype = self.aux["seq"]["pseudo"].argmax(-1)
            mask = self._wt_aatype != -1
            true = self._wt_aatype[mask]
            pred = aatype[..., mask]
            self.aux["log"]["seqid"] = (true == pred).mean()

        self.aux["log"] = to_float(self.aux["log"])
        self.aux["log"].update({"recycles": int(self.aux["num_recycles"]), "models": model_nums})

        if return_aux:
            return self.aux

    for f in (_recycle, run):
        setattr(f, MARKER, True)
    _STOCK.setdefault("_recycle", _af_design.__dict__.get("_recycle"))
    _STOCK.setdefault("run", _af_design.__dict__.get("run"))
    _af_design._recycle = _recycle
    _af_design.run = run
    _LINES.append(status(line("install")))
    atexit.register(_exit_line)
    return {"impl": IMPL, "patched": list(PATCHED), "already": False}


def off_line(reason: str) -> str:
    return _core_report.lever_line(TAG, LEVER, "off", reason=reason, impl=IMPL, origin="kit")


def uninstall() -> None:
    import sys

    d = sys.modules.get("colabdesign.af.design")
    if not d or not installed():
        return
    for n in PATCHED:
        f = _STOCK.get(n)
        if f is not None:
            setattr(d._af_design, n, f)
        elif n in d._af_design.__dict__:
            delattr(d._af_design, n)


def installed() -> bool:
    import sys

    d = sys.modules.get("colabdesign.af.design")
    return bool(d and all(getattr(getattr(d._af_design, n, None), MARKER, False) for n in PATCHED))


def evidence() -> dict:
    if not installed():
        return {}
    return {**census(), "patched": list(PATCHED), "lines": list(_LINES)}
