"""Stub packages and helpers for CPU tests."""

import importlib
import importlib.util
import json
import os
import shutil
import sys
from typing import Optional

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPT_DIR = os.path.dirname(PKG_DIR)
TREE = os.path.dirname(OPT_DIR)
PALLAS = os.path.join(OPT_DIR, "forward", "af2_pallas_flash")
PINS = os.path.join(TREE, "stock", "PINS.json")
GPU = {"name": "NVIDIA H100 80GB HBM3", "memory_mib": 81559, "cc": "9.0"}


BINDCRAFT = os.path.join(TREE, "stock", "src", "bindcraft")
EXAMPLE_PDB = os.path.join(BINDCRAFT, "example", "PDL1.pdb")
DSSP = os.path.join(BINDCRAFT, "functions", "dssp")
SKIP_DSSP = (
    "BindCraft's design step runs its DSSP executable (settings optimise_beta), which this tree does not carry: "
    "`bash run.sh install` (or `python -I stock/check_pins.py --fetch`) fetches it into "
    "stock/src/bindcraft/functions/ first"
)


def dssp_present() -> bool:
    return os.path.isfile(DSSP) and os.access(DSSP, os.X_OK)


BINDCRAFT_IMPORTS = ("numpy", "pandas", "scipy", "matplotlib", "Bio")


def bindcraft_stack_missing() -> list:
    return [m for m in BINDCRAFT_IMPORTS if importlib.util.find_spec(m) is None]


SKIP_BINDCRAFT = (
    f"BindCraft's design step imports {', '.join(BINDCRAFT_IMPORTS)}; missing here: pip install -e opt[test]"
)


def tree_present() -> bool:
    return os.path.isfile(PINS) and os.path.isfile(os.path.join(BINDCRAFT, "functions", "colabdesign_utils.py"))


def nvidia_smi_stub(tmp: str, gpu: dict = None) -> str:
    gpu = GPU if gpu is None else gpu
    d = os.path.join(tmp, "bin")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "nvidia-smi")
    fields = {"name": gpu.get("name", ""), "memory.total": gpu.get("memory_mib", ""), "compute_cap": gpu.get("cc", "")}
    with open(p, "w") as fh:
        fh.write(
            f"#!{sys.executable}\nimport sys\nF = {fields!r}\n"
            "q = [a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--query-gpu=')]\n"
            "names = q[0].split(',') if q else ['name', 'memory.total', 'compute_cap']\n"
            "print(', '.join(str(F[n.strip()]) for n in names))\n"
        )
    os.chmod(p, 0o755)
    return d


def pins() -> dict:
    with open(PINS, "r", encoding="utf-8") as fh:
        return json.load(fh)


STUBSITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubsite")


def _dist_info(root: str, name: str, version: str, direct_url: dict = None, record: list = None):
    d = os.path.join(root, f"{name.replace('-', '_')}-{version}.dist-info")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "METADATA"), "w") as fh:
        fh.write(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    if direct_url is not None:
        with open(os.path.join(d, "direct_url.json"), "w") as fh:
            json.dump(direct_url, fh)
    if record is not None:
        with open(os.path.join(d, "RECORD"), "w") as fh:
            fh.write("".join(f"{r},,\n" for r in record))
    return d


def make_stub_stack(tmp: str, commit: str = None, versions: dict = None, with_record: bool = False) -> str:
    """Build a site directory of stub packages.

    Put it first on sys.path or PYTHONPATH so the stubs take precedence.
    """
    p = pins()
    commit = commit or p["upstream"]["colabdesign"]["commit"]
    v = {
        "colabdesign": p["upstream"]["colabdesign"]["version"],
        "jax": p["pins"]["jax"],
        "jaxlib": p["pins"]["jaxlib"],
        "dm-haiku": p["pins"]["dm-haiku"],
        "numpy": p["pins"]["numpy"],
        "jax-cuda12-plugin": p["pins"]["jax-cuda12-plugin"],
    }
    v.update(versions or {})
    site = os.path.join(tmp, "site")
    if os.path.isdir(site):
        shutil.rmtree(site)
    shutil.copytree(STUBSITE, site, ignore=shutil.ignore_patterns("__pycache__", "README.md"))
    files = sorted(os.path.relpath(os.path.join(d, f), site) for d, _, fs in os.walk(site) for f in fs)
    _dist_info(
        site,
        "colabdesign",
        v["colabdesign"],
        {
            "url": "https://github.com/sokrypton/ColabDesign.git",
            "vcs_info": {"commit_id": commit, "requested_revision": commit, "vcs": "git"},
        },
        record=files if with_record else None,
    )
    for name in ("jax", "jaxlib", "dm-haiku", "numpy", "jax-cuda12-plugin"):
        _dist_info(site, name, v[name])
    importlib.invalidate_caches()
    return site


def make_params(root: str, models=(1, 2, 3, 4, 5)) -> str:
    d = os.path.join(root, "params")
    os.makedirs(d, exist_ok=True)
    for k in models:
        open(os.path.join(d, f"params_model_{k}_multimer_v3.npz"), "a").close()
    return root


def write_target(path: str, chains=("A",), n_res: int = 108) -> str:
    lines = []
    i = 1
    for c in chains:
        for r in range(1, n_res + 1):
            lines.append(f"ATOM  {i:5d}  N   ALA {c}{r:4d}    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           N")
            lines.append(
                f"ATOM  {i + 1:5d}  CA  ALA {c}{r:4d}    {1.5:8.3f}{0.0:8.3f}{float(r):8.3f}  1.00 20.00           C"
            )
            i += 2
        lines.append("TER")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\nEND\n")
    return path


class StubState:
    def __init__(self):
        from colabdesign_opt import stack

        self.stack = stack
        self.env = dict(os.environ)
        self.path = list(sys.path)
        self.mods = set(sys.modules)

    def restore(self):
        os.environ.clear()
        os.environ.update(self.env)
        sys.path[:] = self.path
        for m in list(sys.modules):
            if m not in self.mods and (
                m.startswith("colabdesign")
                and not m.startswith("colabdesign_opt")
                or m == "jax"
                or m.startswith("jax.")
            ):
                del sys.modules[m]
        self.stack.reset_for_tests()
        importlib.invalidate_caches()


def host_nvidia_smi() -> Optional[str]:
    return shutil.which("nvidia-smi")


def child_env(site: str, **extra) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "COLABDESIGN_OPT",
                "COLABDESIGN_PARAMS_DIR",
                "AF_PALLAS_",
                "MODEL_OPT",
                "JAX_COMPILATION_CACHE_DIR",
                "JAX_PERSISTENT_CACHE_",
            )
        )
    }
    env["PYTHONPATH"] = os.pathsep.join([site, OPT_DIR] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONDONTWRITEBYTECODE"] = env["MODEL_OPT_VERBOSE"] = "1"
    env.setdefault("STUB_EXAMPLE_PDB", EXAMPLE_PDB)
    # Keep caches under the test's temporary directory, not ~/.cache.
    env["XDG_CACHE_HOME"] = os.path.join(os.path.dirname(os.path.abspath(site)), "xdg")
    env.update(extra)
    return env


# Script for a child process that runs `launch.main` and writes its results to JSON.
ARM_PROBE = (
    "import json, os, sys\n"
    "from colabdesign_opt import bindcraft, launch, units\n"
    "arm, probe, argv = sys.argv[1], sys.argv[2], sys.argv[3:]\n"
    "seen, runs = [], {}\n"
    "units.set_step_callback(lambda step, state: seen.append([step, state]))\n"
    "_run_design = bindcraft.run_design\n"
    "def run_design(prep, **kw):\n"
    "    run = _run_design(prep, **kw)\n"
    "    runs[str(kw['seed'])] = run\n"
    "    return run\n"
    "bindcraft.run_design = run_design\n"
    "rc = launch.main(arm, argv)\n"
    "rows = units.rows()\n"
    "if runs:\n"
    "    rows = rows + [units.end_row(next(iter(runs.values()))['terminate'], rows)]\n"
    "json.dump({'rows': rows, 'callback': seen, 'xla_flags': "
    "os.environ.get('XLA_FLAGS'), 'runs': runs}, open(probe, 'w'), default=str)\n"
    "sys.exit(rc)\n"
)


def arm_cmd(arm: str, probe: str, launcher_argv):
    import sys as _sys

    return [_sys.executable, "-s", "-c", ARM_PROBE, arm, probe, *launcher_argv]


def read_probe(probe: str) -> dict:
    import json as _json

    with open(probe) as fh:
        return _json.load(fh)
