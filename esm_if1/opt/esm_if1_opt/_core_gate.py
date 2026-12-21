"""Check that opt_core meets the kit's pinned minimum version, without importing it.

Kits call `gate(__file__)` before importing opt_core. Uses only the standard library, since opt_core
may not be installed.
"""

import importlib.util
import json
import os
import re
import sys

EXIT_NOT_ACTIVE = 3
PIN_TABLE = "opt_core"  # [tool.opt_core] in the kit's pyproject.toml.
PIN_KEYS = ("path", "version")
_PIN_LINE = re.compile(r'^\s*([A-Za-z0-9_]+)\s*=\s*"([^"]*)"\s*(?:#.*)?$')


class CoreGateRefused(SystemExit):
    def __init__(self, line, reason, code=EXIT_NOT_ACTIVE):
        super().__init__(code)
        self.line, self.reason = line, reason


def version_tuple(text):
    """Parse a version string into a tuple of ints.

    Non-numeric parts sort before any number.
    """
    return tuple(int(p) if p.isdigit() else -1 for p in str(text or "").strip().split("."))


def read_table(pyproject_path, table):
    try:
        import tomllib  # noqa: PLC0415
    except ModuleNotFoundError:
        tomllib = None
    if tomllib is not None:
        with open(pyproject_path, "rb") as fh:
            node = tomllib.load(fh)
        for part in table.split("."):
            node = node.get(part, {}) if isinstance(node, dict) else {}
        return {k: v for k, v in node.items() if isinstance(v, str)} if isinstance(node, dict) else {}
    out, inside = {}, False
    with open(pyproject_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.split("#", 1)[0].strip()
            if s.startswith("["):
                inside = s.replace(" ", "") == "[" + table + "]"
                continue
            m = _PIN_LINE.match(ln) if inside else None
            if m:
                out[m.group(1)] = m.group(2)
    return out


def find_pyproject(anchor, max_up=3):
    d = os.path.abspath(anchor if os.path.isdir(anchor) else os.path.dirname(anchor))
    for _ in range(max_up + 1):
        pp = os.path.join(d, "pyproject.toml")
        if os.path.isfile(pp) and read_table(pp, "tool." + PIN_TABLE):
            return pp
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def kit_tag(pyproject_path, fallback):
    return (read_table(pyproject_path, "project").get("name") if pyproject_path else None) or fallback


def installed_core():
    """Locate opt_core without importing it and read its `__version__`."""
    try:
        spec = importlib.util.find_spec("opt_core")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin or not os.path.isfile(spec.origin):
        return None
    package_dir = os.path.dirname(os.path.abspath(spec.origin))
    version = None
    try:
        with open(spec.origin, "r", encoding="utf-8") as fh:
            m = re.search(r'^__version__\s*=\s*"([^"]+)"', fh.read(), re.M)
        version = m.group(1) if m else None
    except OSError:
        pass
    return {"package_dir": package_dir, "root": os.path.dirname(package_dir), "version": version}


def _refuse(tag, reason, detail, stream):
    line = "[%s] NOT ACTIVE: reason=%s%s" % (tag, reason, detail)
    (stream or sys.stderr).write(line + "\n")
    (stream or sys.stderr).flush()
    raise CoreGateRefused(line, reason.split(":", 1)[0])


def gate(anchor, tag=None, stream=None):
    """Exit with status 3 unless opt_core meets the kit's pinned minimum version."""
    pp = find_pyproject(anchor)
    here = os.path.abspath(anchor) if os.path.isdir(anchor) else os.path.dirname(os.path.abspath(anchor))
    tag = tag or kit_tag(pp, os.path.basename(here))
    if pp is None:
        _refuse(
            tag, "core_pin_unreadable", ": no pyproject.toml with [tool.%s] at or above %s" % (PIN_TABLE, here), stream
        )
    pin = read_table(pp, "tool." + PIN_TABLE)
    missing = [k for k in PIN_KEYS if not pin.get(k)]
    if missing:
        _refuse(
            tag, "core_pin_unreadable", ": %s [tool.%s] is missing %s" % (pp, PIN_TABLE, ", ".join(missing)), stream
        )
    want_v, pin_path = pin["version"], pin["path"]
    core = installed_core()
    if core is None:
        _refuse(
            tag,
            "core_missing:opt_core",
            " (requires opt_core >= v%s at %s, but opt_core was not found on sys.path)" % (want_v, pin_path),
            stream,
        )
    if core["version"] is None or version_tuple(core["version"]) < version_tuple(want_v):
        _refuse(
            tag,
            "core_mismatch",
            ": requires opt_core >= v%s at %s, found v%s at %s"
            % (want_v, pin_path, core["version"] or "?", core["root"]),
            stream,
        )
    return {"pinned": {"path": pin_path, "version": want_v, "pyproject": pp}, "installed": core, "tag": tag}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(gate(sys.argv[1] if len(sys.argv) > 1 else os.getcwd()), indent=1) + "\n")
