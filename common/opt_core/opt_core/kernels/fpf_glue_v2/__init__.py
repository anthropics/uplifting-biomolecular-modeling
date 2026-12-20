"""Swap in restructured Triton kernels for triangle attention and transition layers.

install() must run before other modules import the functions it patches. Calls with unsupported
arguments or a shape missing from GLUE_CELLS.json fall back to the original functions. Accumulation
order is unchanged, so results should match the original kernels exactly.
"""

import os, json, sys
import torch

__version__ = "2.2-glue-sm100-20260823-rc2"
_HERE = os.path.dirname(os.path.abspath(__file__))
_STATE = {
    "installed": False,
    "resolved": False,
    "patched": set(),
    "cells": {},
    "why": "",
    "calls": {
        "prologue_v4": 0,
        "prologue_v4_padded": 0,
        "epilogue_v3": 0,
        "transition_ws": 0,
        "prologue_passthru": 0,
        "prologue_padded_passthru": 0,
        "epilogue_passthru": 0,
        "transition_passthru": 0,
    },
}


def _say(msg):
    sys.stderr.write(f"[fpf_glue_v2] {msg}\n")


def _triton_mm():
    try:
        import triton

        p = triton.__version__.split(".")
        return f"{p[0]}.{p[1]}"
    except Exception:
        return "?"


# Messages used if these GPUs have no entry in GLUE_CELLS.json.
MEASURED_OFF_CC = {"10.3": "B300: using the default kernels", "8.0": "A100: using the default kernels"}


def resolve_cells(device=None, path=None, *, cc=None, triton=None):
    """Return the tuned kernel configs for this GPU and Triton version, or {} if none.

    On an untested Triton version, the GPU's configs still apply unless FPF_GLUE_V2_ALLOW_TRITON=0.
    """
    path = path or os.environ.get("FPF_GLUE_CELLS_JSON") or os.path.join(_HERE, "GLUE_CELLS.json")
    try:
        with open(path) as _fh:
            doc = json.load(_fh)
    except Exception as e:
        _STATE["why"] = f"failed to read the tuned configuration file ({e!r})"
        return {}
    if cc is None:
        if not torch.cuda.is_available():
            _STATE["why"] = "CUDA not available"
            return {}
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        cap = torch.cuda.get_device_capability(dev)
        key_cc = f"{cap[0]}.{cap[1]}"
    else:
        key_cc = str(cc)
    tmm = triton if triton is not None else _triton_mm()
    ent = doc.get("by_cc_triton", {}).get(f"{key_cc}|{tmm}")
    note = ""
    if ent is None:
        ent = doc.get("by_cc", {}).get(key_cc)
        if ent is not None and tmm not in doc.get("triton_tested", []):
            if os.environ.get("FPF_GLUE_V2_ALLOW_TRITON", "") == "0":
                _say(
                    f"tuned configurations for cc {key_cc} were verified on triton {doc.get('triton_tested')}, not "
                    f"{tmm}. Falling back to the default kernels because FPF_GLUE_V2_ALLOW_TRITON=0 is set."
                )
                _STATE["why"] = f"triton {tmm} unverified, opted out (FPF_GLUE_V2_ALLOW_TRITON=0)"
                return {}
            _say(
                f"WARNING: tuned configurations for cc {key_cc} were verified on triton {doc.get('triton_tested')}, "
                f"not {tmm}. Using '{ent}' anyway. Set FPF_GLUE_V2_ALLOW_TRITON=0 to use the default kernels."
            )
            note = f" (not verified on triton {tmm})"
    if ent is None:
        if key_cc in MEASURED_OFF_CC:
            _STATE["why"] = f"no tuned configurations for cc {key_cc} ({MEASURED_OFF_CC[key_cc]})"
        else:
            _STATE["why"] = (
                f"no tuned configurations for cc {key_cc} (available for cc {sorted(doc.get('by_cc', {}))}), "
                "using the default kernels"
            )
        return {}
    cells = doc["entries"][ent]
    _STATE["why"] = f"cc {key_cc}, triton {tmm}: using configuration '{ent}'{note}"
    return {k: v for k, v in cells.items() if isinstance(v, dict) and "cfg" in v}


def _fpf_append(path, txt):
    with open(path, "a") as _fh:
        _fh.write(txt)


def install(verbose=True, modules=None):
    """Patch the kernel modules and return the active configs by family.

    Idempotent. An empty dict means the original kernels stay in use.
    """
    if not _STATE["cells"] and not _STATE.get("resolved"):
        cells = resolve_cells()
        # Comma-separated kernel families to patch.
        fams = os.environ.get("PTX_GLUE_V2_FAMILIES", "prologue,epilogue,transition").split(",")
        _STATE["cells"] = {k: v for k, v in cells.items() if k in fams}
        _STATE["resolved"] = True
        if verbose:
            if not _STATE["cells"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _say(
                    (
                        f"tuned configurations ({_STATE['why']}): "
                        + ", ".join(f"{k}={v['cfg']}" for k, v in _STATE["cells"].items())
                    )
                    if _STATE["cells"]
                    else f"no-op ({_STATE['why']})"
                )
        try:
            import atexit

            rep = os.environ.get("PTX_LEVER_REPORT")
            if rep:

                def _dump():
                    try:
                        _fpf_append(
                            rep,
                            json.dumps(
                                {
                                    "fpf_glue_v2": {
                                        "version": __version__,
                                        "why": _STATE["why"],
                                        "cells": {k: v["cfg"] for k, v in _STATE["cells"].items()},
                                        "patched": sorted(_STATE["patched"]),
                                        "calls": _STATE["calls"],
                                    }
                                }
                            )
                            + "\n",
                        )
                    except Exception:
                        pass

                atexit.register(_dump)
        except Exception:
            pass
    cells = _STATE["cells"]
    if not cells:
        _STATE["installed"] = True
        return cells
    from . import kernels as GK

    want = {
        "prologue": "fpf_triatt_pro.prologue",
        "epilogue": "fpf_triatt_epi.epilogue",
        "transition": "fpf_transition.transition",
    }
    if modules is None:
        import importlib

        modules = [importlib.import_module(m).__name__ for m in want.values()]
    modules = set(modules)

    if "prologue" in cells and want["prologue"] in modules and "prologue" not in _STATE["patched"]:
        import fpf_triatt_pro.prologue as PRO

        # (channels, heads * head_dim)
        pc = dict(cells["prologue"]["cfg"])
        pshape = tuple(cells["prologue"]["shape"])
        _orig_pro = PRO.triatt_prologue

        def triatt_prologue(module, z, ending=False, ln_mode="fused", x_ln=None, write_x=False, cfg=None, **kw):
            if (
                ln_mode == "stock"
                and not write_x
                and cfg is None
                and not kw
                and x_ln is not None
                and x_ln.is_cuda
                and not ending
            ):
                cch = PRO.get_cache(module, x_ln.device)
                if (
                    (cch["C"], cch["H"] * cch["D"]) == pshape
                    and x_ln.dim() == 3
                    and x_ln.is_contiguous()
                    and x_ln.dtype == torch.bfloat16
                ):
                    _STATE["calls"]["prologue_v4"] += 1
                    return GK.prologue_v4(module, x_ln, cch, pc)
            _STATE["calls"]["prologue_passthru"] += 1
            return _orig_pro(module, z, ending=ending, ln_mode=ln_mode, x_ln=x_ln, write_x=write_x, cfg=cfg, **kw)

        triatt_prologue.__wrapped__ = _orig_pro
        PRO.triatt_prologue = triatt_prologue
        _STATE["patched"].add("prologue")
        # Also patch the padded-layout entry point.
        _orig_pad = getattr(PRO, "triatt_prologue_padded", None)
        if _orig_pad is not None:

            def triatt_prologue_padded(module, z, out, ending=False, ln_mode="stock", x_ln=None, cfg=None, **kw):
                if (
                    ln_mode == "stock"
                    and cfg is None
                    and not kw
                    and not ending
                    and x_ln is not None
                    and x_ln.is_cuda
                    and isinstance(out, dict)
                ):
                    cch = PRO.get_cache(module, x_ln.device)
                    if (
                        (cch["C"], cch["H"] * cch["D"]) == pshape
                        and x_ln.dim() == 3
                        and x_ln.is_contiguous()
                        and x_ln.dtype == torch.bfloat16
                        and all(k_ in out for k_ in ("q", "k", "v", "bias"))
                    ):
                        _STATE["calls"]["prologue_v4_padded"] = _STATE["calls"].get("prologue_v4_padded", 0) + 1
                        return GK.prologue_v4_padded(module, x_ln, cch, pc, out)
                _STATE["calls"]["prologue_padded_passthru"] = _STATE["calls"].get("prologue_padded_passthru", 0) + 1
                return _orig_pad(module, z, out, ending=ending, ln_mode=ln_mode, x_ln=x_ln, cfg=cfg, **kw)

            triatt_prologue_padded.__wrapped__ = _orig_pad
            PRO.triatt_prologue_padded = triatt_prologue_padded
            _STATE["patched"].add("prologue_padded")

    if "epilogue" in cells and want["epilogue"] in modules and "epilogue" not in _STATE["patched"]:
        import fpf_triatt_epi.epilogue as EPI

        # (channels, heads, head_dim)
        ec = dict(cells["epilogue"]["cfg"])
        eshape = tuple(cells["epilogue"]["shape"])
        _orig_epi = EPI.triatt_epilogue

        def triatt_epilogue(
            o, g, wo16, z=None, *, ending=False, residual=False, out=None, cfg=None, woT16=None, o_layout="ihjd", **kw
        ):
            if (
                cfg is None
                and o_layout == "ihjd"
                and not kw
                and o.is_cuda
                and o.dim() in (4, 5)
                and o.dtype == torch.bfloat16
            ):
                H, D = o.shape[-3], o.shape[-1]
                if (wo16.shape[0], H, D) == eshape and (H * D) % ec.get("KC", 64) == 0:
                    _STATE["calls"]["epilogue_v3"] += 1
                    return GK.epilogue_v3(o, g, wo16, z, ending=ending, residual=residual, out=out, cfg=ec, woT16=woT16)
            _STATE["calls"]["epilogue_passthru"] += 1
            return _orig_epi(
                o, g, wo16, z, ending=ending, residual=residual, out=out, cfg=cfg, woT16=woT16, o_layout=o_layout, **kw
            )

        triatt_epilogue.__wrapped__ = _orig_epi
        EPI.triatt_epilogue = triatt_epilogue
        _STATE["patched"].add("epilogue")

    if "transition" in cells and want["transition"] in modules and "transition" not in _STATE["patched"]:
        import fpf_transition.transition as TR

        # (channels, hidden_dim)
        tc = dict(cells["transition"]["cfg"])
        tshape = tuple(cells["transition"]["shape"])
        _orig_launch = TR._launch

        def _launch(y2d, cache, out2d, res2d=None, ln_mode=0, **kw):
            if (
                ln_mode == 0
                and not kw
                and y2d.is_cuda
                and y2d.dim() == 2
                and y2d.shape[1] == tshape[0]
                and cache["wo16"].shape[1] == tshape[1]
                and y2d.stride(1) == 1
                and out2d.stride(1) == 1
            ):
                _STATE["calls"]["transition_ws"] += 1
                return GK.transition_v3(y2d, cache, out2d, res2d=res2d, cfg=tc)
            _STATE["calls"]["transition_passthru"] += 1
            return _orig_launch(y2d, cache, out2d, res2d=res2d, ln_mode=ln_mode, **kw)

        _launch.__wrapped__ = _orig_launch
        TR._launch = _launch
        _STATE["patched"].add("transition")

    _STATE["installed"] = all(f in _STATE["patched"] for f in cells)
    return cells


def stats():
    return dict(_STATE)
