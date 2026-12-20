"""Format the status lines printed by the ChromBPNet kit's entry points."""

import os
import sys

PREFIX = "[chrombpnet-opt]"
OFF_LINE = PREFIX + " NOT ACTIVE mode=off (original ChromBPNet)"


def gpu_word(gpu) -> str:
    g = gpu or {}
    cls = g.get("class")
    if cls and cls != "unknown":
        return cls
    return "none" if not g.get("compute_cap") and not g.get("available", True) else "unknown"


def mode_line(rep: dict) -> str:
    mode = rep.get("mode")
    if mode == "off" and not rep.get("reason"):
        return OFF_LINE
    if not rep.get("active"):
        return "{} NOT ACTIVE mode={} reason={}".format(PREFIX, mode, rep.get("reason"))
    # Mode `exact` runs convolutions in FP32, and `fast` allows TF32.
    line = "{} ACTIVE mode={} route={} kit={} gpu={} det={} precision={}".format(
        PREFIX,
        mode,
        rep.get("route"),
        rep.get("kit_version"),
        gpu_word(rep.get("gpu")),
        1 if rep.get("det") else 0,
        "fp32" if rep.get("det") else "tf32",
    )
    if rep.get("multi"):
        line += " multi={}".format(int(rep["multi"]))  # Number of items that `pred_bw --items` runs in one process.
    return line


def print_mode_line(rep: dict, stream=None) -> str:
    line = mode_line(rep)
    out = stream or sys.stdout
    out.write(line + "\n")
    out.flush()
    return line


def ignored_line(names, reason: str) -> str:
    """Format the line naming internal environment variables removed for this run."""
    return "{} NOTE: ignoring {} ({}).".format(PREFIX, ",".join(names), reason)


def print_ignored(rep: dict, stream=None):
    names = list(rep.get("ignored") or [])
    if not names:
        return None
    line = ignored_line(names, "set in the environment, but reserved for chrombpnet-opt")
    print(line, file=stream or sys.stderr, flush=True)
    return line


def partial_line(detail: str, exit_code: int = 3) -> str:
    """Format the line reporting that the optimizations may not have run."""
    return (
        "{} NOT ACTIVE: could not confirm that the speed-ups ran: {} (exit code {}). Use --mode off to run "
        "the original ChromBPNet."
    ).format(PREFIX, detail, exit_code)


def print_partial_line(detail: str, exit_code: int = 3, stream=None) -> str:
    line = partial_line(detail, exit_code)
    out = stream or sys.stdout
    out.write(line + "\n")
    out.flush()
    return line


def exit_line(mode: str, **fields) -> str:
    body = " ".join("{}={}".format(k, v) for k, v in fields.items())
    return "{} EXIT pid={} mode={} {}".format(PREFIX, os.getpid(), mode, body).rstrip()


def print_exit(mode: str, stream=None, **fields) -> str:
    line = exit_line(mode, **fields)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line, file=stream or sys.stderr, flush=True)
    if fields.get("rc"):
        print(
            "{} ERROR: pred_bw failed with exit code {}.".format(PREFIX, fields["rc"]),
            file=stream or sys.stderr,
            flush=True,
        )
    elif fields.get("incomplete", "none") != "none":
        print("{} ERROR: some output files were not written.".format(PREFIX), file=stream or sys.stderr, flush=True)
    return line
