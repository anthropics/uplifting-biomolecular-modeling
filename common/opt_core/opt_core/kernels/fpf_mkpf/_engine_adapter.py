"""Rebind Protenix PairformerBlock closures to the wrapped triangle-attention prologue."""

import sys

_P = sys.modules[__package__]


def _rebind_levers_prologue(LEV, orig, new):
    """Replace `orig` with `new` in closures reachable from PairformerBlock.forward."""
    try:
        import protenix.model.modules.pairformer as PF

        fwd = PF.PairformerBlock.forward
        seen = 0
        stack = [fwd]
        visited = set()
        while stack:
            f = stack.pop()
            if id(f) in visited or not hasattr(f, "__code__"):
                continue
            visited.add(id(f))
            for cell in f.__closure__ or ():
                try:
                    v = cell.cell_contents
                except ValueError:
                    continue
                if v is orig:
                    cell.cell_contents = new
                    seen += 1
                elif callable(v) and hasattr(v, "__code__"):
                    stack.append(v)
        _P._STATE["rebound_closure_cells"] = seen
        if seen == 0 and getattr(LEV, "_STATS", {}).get("applied"):
            pass
    except Exception as e:
        _P._STATE["rebound_closure_cells"] = f"ERR {e!r}"[:120]
