"""Stubs and package resets for CPU tests without openfold3 or torch."""

import importlib
import os
import sys
import tempfile
import types


def _pin() -> str:
    import json

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "..", "..", "stock", "PINS.json"), encoding="utf-8") as fh:
        return json.load(fh)["openfold3_version"]


def pins() -> dict:
    import json

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "..", "..", "stock", "PINS.json"), encoding="utf-8") as fh:
        return json.load(fh)


PIN = _pin()
HOOK_TARGETS = (
    "openfold3.core.model.primitives.linear",
    "openfold3.core.model.structure.diffusion_module",
    "openfold3.core.model.latent.pairformer",
    "openfold3.projects.of3_all_atom.model",
)


def stock_src(*rel):
    p = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "stock", "src", *rel)
    )
    if not os.path.isfile(p):
        import unittest

        raise unittest.SkipTest(
            f"stock/src/{'/'.join(rel)} not found. Run run.sh install to install the original source tree "
            "(stock/install_upstream.py)"
        )
    return p


def tree_home():
    import openfold3_ob0_opt.env as env

    return os.path.abspath(env.tree_home())


def core_dir():
    """Return the directory that opt_core is imported from, for a subprocess's PYTHONPATH."""
    import opt_core

    return os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))


def subprocess_pythonpath(home, *extra):
    return os.pathsep.join([os.path.join(home, "opt"), core_dir(), *extra])


def stub_dist(version=PIN):
    """Add a site dir whose openfold3 metadata reports `version`."""
    d = tempfile.mkdtemp(prefix="of3stub_")
    di = os.path.join(d, f"openfold3-{version}.dist-info")
    os.makedirs(di)
    with open(os.path.join(di, "METADATA"), "w") as fh:
        fh.write(f"Metadata-Version: 2.1\nName: openfold3\nVersion: {version}\n")
    with open(os.path.join(di, "RECORD"), "w") as fh:
        fh.write("")
    sys.path.insert(0, d)
    importlib.invalidate_caches()
    return d


def unstub_dist(d):
    if d in sys.path:
        sys.path.remove(d)
    importlib.invalidate_caches()


def reset_package():
    import openfold3_ob0_opt.env as env

    for f in list(sys.meta_path):
        if type(f).__name__ in ("_LeverFinder", "_Finder", "_CounterFinder", "Finder", "_PostImportFinder"):
            sys.meta_path.remove(f)
    for d in list(sys.path):
        if any(os.path.abspath(d).startswith(os.path.abspath(k)) for k in env.kit_dirs()):
            sys.path.remove(d)
    for n in list(sys.modules):
        if (
            n == "openfold3"
            or n.startswith("openfold3.")
            or n.startswith("openfold3_ob0_opt")
            or n in ("of3_fastinit", "of3_graphs", "of3t_levers")
        ):
            del sys.modules[n]
    for k in list(os.environ):
        if k.startswith(("OF3_", "OF3T_", "OF3TP_", "OF3O_", "OPENFOLD3_OB0_OPT")) or k in ("CUBLAS_WORKSPACE_CONFIG",):
            del os.environ[k]
    import openfold3_ob0_opt  # noqa: F401

    return importlib.import_module("openfold3_ob0_opt")


def stub_module(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def stub_model_module():
    class OpenFold3:
        def __init__(self, *a, **k):
            self.built = True

        def forward(self, batch):
            return batch

        def run_trunk(self, batch, num_cycles=1, inplace_safe=False):
            return batch, batch, batch

    return stub_module("openfold3.projects.of3_all_atom.model", OpenFold3=OpenFold3)


def pin_for_pickling(globals_dict):
    """Re-register the calling test module so multiprocessing can pickle its functions."""
    import types

    name = globals_dict["__name__"]
    mod = sys.modules.get(name)
    if mod is None or mod.__dict__ is not globals_dict:
        m = types.ModuleType(name)
        m.__dict__.update(globals_dict)
        sys.modules[name] = m


def kernel_yaml(dirpath, name, triton=True, cueq=False, ds4sci=False, precision=None, pinned=False):
    import os

    words = lambda b: "true" if b else "false"
    text = (
        "model_update:\n"
        "  presets: [predict]\n"
        "  custom:\n"
        "    settings:\n"
        "      memory:\n"
        "        eval:\n"
        f"          use_triton_triangle_kernels: {words(triton)}\n"
        f"          use_cueq_triangle_kernels: {words(cueq)}\n"
        f"          use_deepspeed_evo_attention: {words(ds4sci)}\n"
    )
    if pinned:
        text += "          tune_chunk_size: false\n          chunk_size: 1024\n"
    if precision:
        text += f"pl_trainer_args:\n  precision: {precision}\n"
    p = os.path.join(str(dirpath), name)
    open(p, "w").write(text)
    return p


def caller_yaml(dst_dir, seeds=(1, 2, 3, 4, 5), num_recycles=10, name="own_predict.yml"):
    import yaml
    from openfold3_ob0_opt import modes

    doc = yaml.safe_load(open(os.path.join(tree_home(), modes.KERNELS_OFF_YAML), encoding="utf-8"))
    doc.pop("pl_trainer_args", None)
    doc.setdefault("model_update", {}).setdefault("custom", {}).setdefault("architecture", {}).setdefault("shared", {})[
        "num_recycles"
    ] = int(num_recycles)
    doc["experiment_settings"] = {"seeds": list(seeds)}
    os.makedirs(str(dst_dir), exist_ok=True)
    path = os.path.join(str(dst_dir), name)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, default_flow_style=False, sort_keys=False)
    return path
