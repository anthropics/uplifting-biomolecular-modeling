"""Import the metrics and plotting modules on a background thread during prediction.

Import errors are recorded in STATE["errors"], not raised.
"""

import sys, time, threading, importlib

STAGE2_CHAIN = (
    "scipy.stats",
    "matplotlib",
    "matplotlib.pyplot",
    "chrombpnet.training.metrics",
    "chrombpnet.training.utils.data_utils",
)
STATE = {"started": None, "done": None, "walls_s": {}, "errors": {}, "thread": None, "overlapped": None}


def _run(modules):
    for m in modules:
        t0 = time.time()
        try:
            if m == "matplotlib.pyplot":
                # Headless backend, no display needed.
                import matplotlib

                matplotlib.use("Agg", force=False)
            importlib.import_module(m)
            STATE["walls_s"][m] = round(time.time() - t0, 3)
        except Exception as e:
            STATE["errors"][m] = f"{type(e).__name__}: {str(e)[:120]}"
    STATE["done"] = time.time()


def start(modules=STAGE2_CHAIN):
    if STATE["thread"] is not None:
        return STATE
    # Import shared dependencies on the main thread first to avoid import-lock deadlocks.
    for root in ("numpy", "pandas"):
        importlib.import_module(root)
    STATE["started"] = time.time()
    t = threading.Thread(target=_run, args=(tuple(modules),), name="chrombpnet_k1_preimport", daemon=True)
    STATE["thread"] = t
    t.start()
    return STATE


def join(timeout=None):
    """Wait for the import thread and record a summary in STATE['line']."""
    t = STATE["thread"]
    if t is None:
        STATE["line"] = "preimport: not started"
        return STATE
    STATE["overlapped"] = STATE["done"] is not None
    t.join(timeout)
    tot = round((STATE["done"] or time.time()) - STATE["started"], 3)
    STATE["line"] = (
        f"preimport: {len(STATE['walls_s'])}/{len(STATE['walls_s']) + len(STATE['errors'])} modules imported in "
        f"the background in {tot} s, "
        + ("finished during prediction" if STATE["overlapped"] else "still running after prediction")
        + (f"; import errors {STATE['errors']}" if STATE["errors"] else "")
    )
    return STATE
