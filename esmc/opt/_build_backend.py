"""PEP 517 build backend that adds the kit's autoload .pth to the wheel root.

site.py ignores an ImportError from a .pth line, so the generated line exits if the import fails
while the environment variable `<ENV>` is set to a mode other than `off`.

Usage:
    python _build_backend.py <package> <ENV> <tag> [<exit code>] > <package>_autoload.pth
"""

import base64
import glob
import hashlib
import os
import zipfile

from setuptools import build_meta as _setuptools

HERE = os.path.dirname(os.path.abspath(__file__))
PTH_HEADER = "# opt_core autoload guard: package={package} env={env} tag={tag} exit={exit_code}"
PTH_GUARD = (
    "import os as _o, sys as _s; exec(\"try:\\n import {package}._autoload\\nexcept SystemExit as _x:\\n "
    "_s.stderr.flush(); _o._exit(_x.code if isinstance(_x.code, int) else {exit_code})\\nexcept BaseException as "
    "_e:\\n"
    " if (_o.environ.get('{env}') or '').strip().lower() not in ('', 'off'):\\n"
    "  _s.stderr.write('[{tag}] NOT ACTIVE: {package}._autoload is not importable (%s: %s) under {env}=%s "
    "(exit {exit_code})\\\\n' % (type(_e).__name__, _e, _o.environ.get('{env}'))); _s.stderr.flush(); "
    "_o._exit({exit_code})\\n\")"
)
_PTH_HEADER_RX = r"^# opt_core autoload guard: package=(?P<package>[A-Za-z_][A-Za-z0-9_]*) env=(?P<env>[A-Za-z_][A-Za-z0-9_]*) tag=(?P<tag>[A-Za-z0-9_.-]+) exit=(?P<exit_code>[0-9]+)$"


def pth_text(package, env, tag, exit_code=3):
    """Return the generated text of `<package>_autoload.pth`."""
    for what, value in (("package", package), ("env", env)):
        if not (value and (value[0].isalpha() or value[0] == "_") and all(c.isalnum() or c == "_" for c in value)):
            raise ValueError(f"pth_text: {what}={value!r} is not an identifier")
    if not (tag and all(c.isalnum() or c in "_.-" for c in tag)):
        raise ValueError(f"pth_text: tag={tag!r} must be [A-Za-z0-9_.-]+")
    kw = dict(package=package, env=env, tag=tag, exit_code=int(exit_code))
    return PTH_HEADER.format(**kw) + "\n" + PTH_GUARD.format(**kw) + "\n"


def pth_fields(text):
    """Parse a generated .pth into (package, env, tag, exit_code), or raise ValueError."""
    import re

    first = text.split("\n", 1)[0]
    m = re.match(_PTH_HEADER_RX, first)
    if not m:
        raise ValueError(
            "the .pth does not start with the opt_core autoload guard header (regenerate it: python "
            "_build_backend.py <package> <ENV> <tag>)"
        )
    f = m.groupdict()
    if text != pth_text(f["package"], f["env"], f["tag"], int(f["exit_code"])):
        raise ValueError(
            f"the .pth text differs from pth_text({f['package']!r}, {f['env']!r}, {f['tag']!r}, "
            f"{f['exit_code']}) (regenerate it)"
        )
    return f["package"], f["env"], f["tag"], int(f["exit_code"])


_pths = sorted(glob.glob(os.path.join(glob.escape(HERE), "*_autoload.pth")))
if len(_pths) > 1:
    raise RuntimeError(f"expected at most one *_autoload.pth beside {__file__}, found {_pths}")
PTH = os.path.basename(_pths[0]) if _pths else None


def _add_pth(wheel_directory, wheel_name):
    if PTH is None:
        return wheel_name
    path = os.path.join(wheel_directory, wheel_name)
    data = open(os.path.join(HERE, PTH), "rb").read()
    try:
        pth_fields(data.decode("utf-8"))
    except ValueError as e:
        raise RuntimeError(f"{PTH}: {e}") from None
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            buf = zin.read(item.filename)
            if item.filename.endswith(".dist-info/RECORD"):
                lines = buf.decode().splitlines()
                own = [ln for ln in lines if ln.startswith(item.filename)]
                rest = [ln for ln in lines if ln and not ln.startswith(item.filename)]
                buf = ("\n".join(rest + [f"{PTH},sha256={digest},{len(data)}"] + own) + "\n").encode()
            zout.writestr(item, buf)
        zout.writestr(PTH, data)
    os.replace(tmp, path)
    return wheel_name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = _setuptools.build_wheel(wheel_directory, config_settings, metadata_directory)
    return _add_pth(wheel_directory, name)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    name = _setuptools.build_editable(wheel_directory, config_settings, metadata_directory)
    return _add_pth(wheel_directory, name)


build_sdist = _setuptools.build_sdist
get_requires_for_build_wheel = _setuptools.get_requires_for_build_wheel
get_requires_for_build_editable = getattr(_setuptools, "get_requires_for_build_editable", None)
get_requires_for_build_sdist = _setuptools.get_requires_for_build_sdist
prepare_metadata_for_build_wheel = _setuptools.prepare_metadata_for_build_wheel
prepare_metadata_for_build_editable = getattr(_setuptools, "prepare_metadata_for_build_editable", None)


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (4, 5):
        raise SystemExit(
            "usage: python _build_backend.py <package> <ENV> <tag> [<exit code>]  > <package>_autoload.pth"
        )
    sys.stdout.write(pth_text(*sys.argv[1:4], **({"exit_code": int(sys.argv[4])} if len(sys.argv) == 5 else {})))
