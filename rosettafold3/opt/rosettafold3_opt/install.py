"""Install the kit into its own Python environment (the patched interpreter).

The kit overwrites rf3 files in site-packages, so mode `off` uses a separate environment that this
command leaves unmodified.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from . import _core
from . import report as _report
from . import stack as _stack
from . import tree as _tree

_gates = _core.load("gates")

PREFIX = _report.PREFIX + " install"


def _venv_site_packages(python: str) -> str:
    code = "import sysconfig; print(sysconfig.get_paths()['purelib'])"
    return subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60, check=True).stdout.strip()


def _setuptools_pin() -> str:
    """Return the setuptools pin from environment/requirements.lock, or bare `setuptools`."""
    lock = os.path.join(os.path.dirname(_stack.opt_root()), "environment", "requirements.lock")
    try:
        with open(lock) as fh:
            for line in fh:
                if line.startswith("setuptools=="):
                    return line.strip()
    except OSError:
        pass
    return "setuptools"


def make_venv(stock_python: str, venv_dir: str, lists: _tree.Digests) -> dict:
    if os.path.exists(os.path.join(venv_dir, "bin", "python")):
        raise RuntimeError(f"{venv_dir} already exists. Remove it, or set {_stack.ENV_PYTHON} to use it.")
    ts = _tree.state_of(stock_python, lists)
    _tree.expect(ts, "stock")
    foundry_dir = _tree.locate_of(stock_python, "foundry")
    subprocess.run([stock_python, "-m", "venv", "--system-site-packages", venv_dir], check=True, timeout=600)
    vpy = os.path.join(venv_dir, "bin", "python")
    vsp = _venv_site_packages(vpy)
    parent = json.loads(
        subprocess.run(
            [
                stock_python,
                "-c",
                "import json, site, sys; print(json.dumps([sys.prefix != sys.base_prefix] + site.getsitepackages()))",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    if parent[0]:  # --system-site-packages skips a parent venv, so add its site-packages.
        with open(os.path.join(vsp, "parent_venv.pth"), "w") as fh:
            fh.write("\n".join(parent[1:]) + "\n")
    # If setuptools is missing, install the build backend for run.sh's editable installs.
    if subprocess.run([vpy, "-c", "import setuptools.build_meta"], capture_output=True, timeout=120).returncode != 0:
        subprocess.run(
            [vpy, "-m", "pip", "install", "-q", "--no-deps", _setuptools_pin(), "wheel"], check=True, timeout=600
        )
    for pkg, base in (("rf3", ts.site_packages), ("foundry", foundry_dir)):
        src = os.path.join(base, pkg)
        dst = os.path.join(vsp, pkg)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    ts2 = _tree.state_of(vpy, lists)
    vfd = _tree.locate_of(vpy, "foundry")
    if ts2.site_packages != vsp or vfd != vsp:
        raise RuntimeError(
            f"the venv resolves rf3 from {ts2.site_packages} and foundry from {vfd}, not from "
            f"its own site-packages {vsp}"
        )
    _tree.expect(ts2, "stock")
    return {"python": vpy, "site_packages": vsp, "copied_from": ts.site_packages, "state": ts2.state}


def complete_copy(stock_python: str, stock_site: str, site: str) -> None:
    """Add upstream's configs and foundry_cli to the venv if they are missing."""
    site, package, configs = Path(site), Path(stock_site, "rf3"), Path(stock_site).parent / "configs"
    if not os.access(site, os.W_OK) or [*site.glob("rc_foundry-*")] or not (site / "foundry").is_dir():
        return
    sources = {"rf3": package, "foundry": Path(_tree.locate_of(stock_python, "foundry"), "foundry")}
    # Editable checkouts keep configs outside the package.
    if configs.is_dir() and not (package / "configs").exists():
        sources["rf3/configs"] = configs
        if not (site / "rf3/configs").exists():
            shutil.copytree(configs, site / "rf3/configs")
        if not os.path.lexists(site / "foundry_cli"):
            os.symlink(sources["foundry"].with_name("foundry_cli"), site / "foundry_cli")
    (site / _tree.COPIED_FROM).write_text(json.dumps(sources, default=str))


def _with_python(opt_python: str) -> dict:
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(os.path.abspath(opt_python)) + os.pathsep + env.get("PATH", "")
    env.pop("ROSETTAFOLD3_OPT", None)
    return env


def apply_kit(opt_python: str, kit_home: str, log_path: Optional[str] = None) -> dict:
    """Run install.sh unless its `--check` passes, with the patched interpreter first on PATH."""
    env = _with_python(opt_python)
    out = {"check": None, "apply": None, "kit_line": None}
    r = subprocess.run(
        ["bash", os.path.join(kit_home, "install.sh"), "--check"],
        capture_output=True,
        text=True,
        env=env,
        cwd=kit_home,
        timeout=600,
    )
    out["check"] = {"rc": r.returncode, "out": (r.stdout + r.stderr).strip()[-600:]}
    if r.returncode == 0:
        out["kit_line"] = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else None
        out["already"] = True
    else:
        r2 = subprocess.run(
            ["bash", os.path.join(kit_home, "install.sh")],
            capture_output=True,
            text=True,
            env=env,
            cwd=kit_home,
            timeout=600,
        )
        out["apply"] = {"rc": r2.returncode, "out": (r2.stdout + r2.stderr).strip()[-800:]}
        out["already"] = False
        if r2.returncode != 0:
            raise RuntimeError(
                f"install.sh failed (exit code {r2.returncode}): {(r2.stdout + r2.stderr).strip()[-600:]}"
            )
        out["kit_line"] = r2.stdout.strip().splitlines()[-1] if r2.stdout.strip() else None
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(str(out) + "\n")
    return out


def install_core(opt_python: str) -> dict:
    """Install the pinned opt_core into the patched interpreter and verify it."""
    pinned = _gates.core_pin(_core.PYPROJECT)
    root = _core.pin_path()
    probe = [opt_python, "-c", "import json; from opt_core import gates; print(json.dumps(gates.imported_core()))"]

    def found():
        r = subprocess.run(probe, capture_output=True, text=True, timeout=120)
        return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip().startswith("{") else None

    def is_the_pin(core):
        return (
            core is not None
            and os.path.realpath(core["package_dir"]) == os.path.realpath(os.path.join(root, "opt_core"))
            and _gates.version_tuple(core["version"]) >= _gates.version_tuple(pinned["version"])
        )

    before = found()
    state = "present"
    if not is_the_pin(before):
        r = subprocess.run(
            [opt_python, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", root],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if r.returncode != 0:
            raise RuntimeError(
                f"pip install -e {root} into {opt_python} failed (exit code {r.returncode}): "
                f"{(r.stdout + r.stderr).strip()[-600:]}"
            )
        state = "installed" if before is None else "replaced"
    after = found()
    if not is_the_pin(after):
        raise RuntimeError(
            f"{opt_python} has opt_core {after and after['version']} at {after and after['package_dir']}, "
            f"expected version >= {pinned['version']} at {root} (required by {_core.PYPROJECT})"
        )
    return {
        "state": state,
        "path": root,
        "version": after["version"],
        "package_dir": after["package_dir"],
        "line": f"{state}: opt_core {after['version']} ({root}) on {opt_python}",
    }


def run(
    *,
    make_venv_flag: bool = False,
    addon: bool = True,
    stock_python: Optional[str] = None,
    opt_python: Optional[str] = None,
    log_path: Optional[str] = None,
) -> dict:
    kh = _stack.kit_home()
    lists = _stack.tree_digests()
    spy = stock_python or _stack.stock_python()
    if not os.path.exists(spy):
        raise RuntimeError(
            f"original RF3 interpreter not found: {spy}. Set {_stack.ENV_STOCK_PYTHON} or create stock/venv."
        )
    res = {"stock_python": spy, "kit_home": kh}
    ts_stock = _tree.state_of(spy, lists)
    _tree.expect(ts_stock, "stock")
    res["stock"] = {"state": ts_stock.state, "line": ts_stock.line()}
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"{PREFIX} original interpreter {spy}: {ts_stock.line()}", file=sys.stderr, flush=True)
    opy = opt_python or (os.environ.get(_stack.ENV_PYTHON) or os.path.join(_stack.opt_root(), "venv", "bin", "python"))
    if make_venv_flag and not os.path.exists(opy):
        res["make_venv"] = make_venv(spy, os.path.dirname(os.path.dirname(opy)), lists)
        print(f"{PREFIX} created {opy} from {spy} (state {res['make_venv']['state']})", file=sys.stderr, flush=True)
    elif (
        make_venv_flag
        and opy == os.path.join(_stack.opt_root(), "venv", "bin", "python")
        and not [*Path(opy).parents[1].glob("lib/*/site-packages/rc_foundry-*")]
    ):
        search_path = subprocess.run(
            [opy, "-I", "-c", "import sys; print(*sys.path, sep='\\n')"], capture_output=True, text=True, timeout=60
        ).stdout.splitlines()
        if os.path.realpath(_venv_site_packages(spy)) not in map(os.path.realpath, search_path):
            raise RuntimeError(
                f"{os.path.dirname(os.path.dirname(opy))} was made from a different environment than {spy}. Delete "
                "opt/venv and install again"
            )
    if not os.path.exists(opy):
        raise RuntimeError(
            f"patched interpreter not found: {opy}. Run rosettafold3-opt install --make-venv, or "
            f"set {_stack.ENV_PYTHON}."
        )
    ts_before = _tree.state_of(opy, lists)
    if os.path.realpath(ts_before.site_packages) == os.path.realpath(ts_stock.site_packages):
        raise RuntimeError(
            "the patched interpreter uses rf3 from the original interpreter's site-packages "
            f"({ts_stock.site_packages}). The two interpreters must use separate site-packages."
        )
    # Replace outdated copies of the kit's patched files. Other changes are rejected.
    if addon and ts_before.state != "stock" and ts_before.shas != lists.patched:
        subprocess.run(
            ["bash", os.path.join(kh, "install.sh"), "--rebind"],
            env=_with_python(opy),
            cwd=kh,
            stdout=subprocess.DEVNULL,
            timeout=600,
        )
        ts_before = _tree.state_of(opy, lists)
    _tree.expect(ts_before, "stock", "patched")
    complete_copy(spy, ts_stock.site_packages, ts_before.site_packages)
    res["opt_before"] = {"state": ts_before.state, "line": ts_before.line()}
    res["core"] = install_core(opy)
    print(f"{PREFIX} core {res['core']['line']}", file=sys.stderr, flush=True)
    if addon:
        res["kit"] = apply_kit(opy, kh, log_path=log_path)
        ts_after = _tree.state_of(opy, lists)
        _tree.expect(ts_after, "patched")
    else:  # Skipping install.sh must leave the rf3 files unchanged.
        res["kit"] = {"check": None, "apply": None, "kit_line": None, "already": None, "skipped": True}
        ts_after = _tree.state_of(opy, lists)
        _tree.expect(ts_after, ts_before.state)
        print(
            f"{PREFIX} kit files not installed (--no-addon): {opy} {ts_after.line()}. Run `rosettafold3-opt install` "
            "(run.sh install) to install the five rf3 files.",
            file=sys.stderr,
            flush=True,
        )
    res["opt_python"] = opy
    res["opt"] = {"state": ts_after.state, "line": ts_after.line()}
    ts_stock2 = _tree.state_of(spy, lists)
    _tree.expect(ts_stock2, "stock")
    if res["kit"].get("kit_line"):
        print(res["kit"]["kit_line"], file=sys.stderr, flush=True)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(f"{PREFIX} patched interpreter {opy}: {ts_after.line()}", file=sys.stderr, flush=True)
    res["status"] = "PASS"
    return res


def summary_line(res: dict) -> str:
    kit = (
        "addon=not_applied(--no-addon)"
        if res["kit"].get("skipped")
        else f"kit_already_installed={res['kit'].get('already')}"
    )
    return f"{PREFIX} {res['status']} stock={res['stock']['state']} opt={res['opt']['state']} {kit}"
