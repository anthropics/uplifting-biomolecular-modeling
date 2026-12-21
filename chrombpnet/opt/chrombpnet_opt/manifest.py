"""Record the mode and optimizations used to produce `pred_bw` outputs.

The manifest is written to the directory of the `-op` prefix.
"""

import datetime as _dt
import json
import os
import platform as _platform

SCHEMA = "chrombpnet_opt.manifest/1"
FILENAME = "opt_manifest.json"
EXCLUDED_REPORT_KEYS = ()


def build(
    report,
    *,
    command=None,
    argv=None,
    arm_argv=None,
    exit_code=None,
    det=None,
    env_proof=None,
    env_stripped=None,
    extra=None,
) -> dict:
    rep = {k: v for k, v in (report or {}).items() if k not in EXCLUDED_REPORT_KEYS}
    return {
        "schema": SCHEMA,
        "written_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": rep.get("mode"),
        "route": rep.get("route"),
        "active": bool(rep.get("active")),
        "reason": rep.get("reason"),
        "levers_applied": list(rep.get("levers_applied") or []),
        "partial": list(rep.get("partial") or []),
        "partial_reasons": list(rep.get("partial_reasons") or []),
        "partial_detection": rep.get("partial_detection"),
        "refused": rep.get("refused"),  # Set when the kit rejected the requested mode.
        "ignored": list(rep.get("ignored") or []),
        "gated": list(rep.get("gated") or []),
        "incomplete": rep.get("incomplete"),  # Completed/total item count, set when outputs are missing.
        "det": det,
        "kit": {
            "root": rep.get("kit"),
            "version": rep.get("kit_version"),
            "integrity": rep.get("kit_integrity"),
            "documented_form": rep.get("documented_form"),
        },
        "gpu": rep.get("gpu"),
        "stack": {
            "package_version": rep.get("package_version"),
            "python": _platform.python_version(),
            "target_gpu": os.environ.get("MODEL_OPT_TARGET_GPU") or None,
            "notes": list(rep.get("notes") or []),
        },
        "env_proof": env_proof,
        "env_stripped": env_stripped,
        "command": command,
        "argv": list(argv) if argv is not None else None,
        "arm_argv": list(arm_argv) if arm_argv is not None else None,
        "exit_code": exit_code,
        "chrombpnet_opt_env": os.environ.get("CHROMBPNET_OPT"),
        "activation_report": rep,
        **(extra or {}),
    }


def output_dir(output_prefix: str) -> str:
    return os.path.realpath(os.path.expanduser(os.path.dirname(output_prefix)))


def write(out_dir: str, report, **kw) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, FILENAME)
    man = build(report, **kw)
    tmp = "{}.{}.tmp".format(path, os.urandom(4).hex())  # Other jobs may be writing to the same directory.
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def read(out_dir_or_path: str) -> dict:
    path = out_dir_or_path if out_dir_or_path.endswith(".json") else os.path.join(out_dir_or_path, FILENAME)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
