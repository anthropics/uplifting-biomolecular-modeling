"""Check the ChromBPNet weight files under DIR against their pinned SHA-256 hashes.

If chrombpnet_recompiled.h5 is absent, first try to build it from bias_scaled.h5 and nobias.h5,
recombined into one Keras model file the way upstream composes them for training.

    python -m chrombpnet_opt.weights DIR
"""

import importlib.util
import os
import shlex
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import stack

PINS_RELPATH = os.path.join("stock", "PINS.json")
CHECK_PINS_RELPATH = os.path.join("stock", "check_pins.py")
ROOT_KEY = "root"
ORIGIN = {
    "bias_scaled.h5": (
        "extract model.bias_scaled.fold_0.ENCSR637XSC.h5 from ENCODE ENCFF142IOR "
        "(https://www.encodeproject.org/files/ENCFF142IOR/)"
    ),
    "nobias.h5": (
        "extract model.chrombpnet_nobias.fold_0.ENCSR637XSC.h5 from ENCODE ENCFF142IOR "
        "(https://www.encodeproject.org/files/ENCFF142IOR/)"
    ),
    "chrombpnet_recompiled.h5": "run.sh install --weights DIR builds it from bias_scaled.h5 and nobias.h5",
}
RECOMBINED = "chrombpnet_recompiled.h5"
COMPONENTS = ("bias_scaled.h5", "nobias.h5")
# Upstream's log-counts combination (chrombpnet_with_bias_model.py).
LOGSUMEXP_SRC = "lambda x: tf.math.reduce_logsumexp(x, axis=-1, keepdims=True)"
# Hardcoded so the saved model does not depend on the install path.
LOGSUMEXP_FILENAME = "chrombpnet_with_bias_model.py"


def pin_gate(tree: Optional[str] = None):
    """Load the kit's stock/check_pins.py as a module."""
    path = os.path.join(tree or stack.tree_home(), CHECK_PINS_RELPATH)
    spec = importlib.util.spec_from_file_location("chrombpnet_stock_check_pins", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_steady(path: str) -> bool:
    """Return False if any symlink along `path` is broken or under /proc."""
    try:
        links = [p for p in (Path(path), *Path(path).parents) if stat.S_ISLNK(p.lstat().st_mode)]
        return all(
            (folder := p.parent.resolve(strict=True)).parts[1:2] != ("proc",) and is_steady(folder / os.readlink(p))
            for p in links
        )
    except (OSError, RuntimeError):
        return False


def recombine(bias_h5: str, nobias_h5: str, out_h5: str) -> str:
    """Combine the bias and no-bias models into one Keras HDF5 model on the CPU.

    Follows chrombpnet.training.models.chrombpnet_with_bias_model.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow.keras.layers import Add, Concatenate, Input, Lambda
    from tensorflow.keras.models import Model, load_model

    wo_bias = load_model(nobias_h5, compile=False, custom_objects={"tf": tf})
    wo_bias._name = "model_wo_bias"
    bias = load_model(bias_h5, compile=False, custom_objects={"tf": tf})
    bias._name = "model"
    inp = Input(shape=tuple(wo_bias.inputs[0].shape[1:]), name="sequence")
    out, bias_out = wo_bias(inp), bias(inp)
    # Bind `tf` as a global, not a closure, so upstream's loader can resolve it.
    logsumexp = eval(compile(LOGSUMEXP_SRC, LOGSUMEXP_FILENAME, "eval"), {"tf": tf, "__name__": "__main__"})
    concat = Concatenate(axis=-1, name="concatenate")([out[1], bias_out[1]])
    profile = Add(name="logits_profile_predictions")([out[0], bias_out[0]])
    counts = Lambda(logsumexp, name="logcount_predictions")(concat)
    Model(inputs=[inp], outputs=[profile, counts]).save(out_h5, include_optimizer=False, save_format="h5")
    return out_h5


def build_missing(root: str, files: List[Tuple[str, str, int]], gate, stream) -> Optional[str]:
    """Build chrombpnet_recompiled.h5 if absent and both components match their pinned hashes."""
    want = {os.path.basename(rel): (rel, sha) for rel, sha, _ in files}
    if RECOMBINED not in want or any(c not in want for c in COMPONENTS):
        return None
    out = os.path.join(root, want[RECOMBINED][0])
    if os.path.isfile(out):
        return None
    parts = [os.path.join(root, want[c][0]) for c in COMPONENTS]
    if not all(
        os.path.isfile(p) and is_steady(p) and gate.sha256_file(p) == want[c][1] for p, c in zip(parts, COMPONENTS)
    ):
        return None
    print("BUILDING  {}  from {} + {} (takes less than a minute)".format(out, *COMPONENTS), file=stream)
    stream.flush()
    private = None
    try:
        private = tempfile.mkdtemp()  # Keras opens files by path, so give it private copies.
        copies = [shutil.copyfile(p, os.path.join(private, c)) for p, c in zip(parts, COMPONENTS)]
        if [gate.sha256_file(p) for p in copies] != [want[c][1] for c in COMPONENTS]:
            raise OSError("a model file changed while it was being copied")
        built = Path(recombine(*copies, os.path.join(private, RECOMBINED))).read_bytes()
        Path(out + ".part").unlink(missing_ok=True)
        with open(out + ".part", "xb") as part:  # Open exclusively so that an existing file is never written to.
            part.write(built)
        os.replace(part.name, out)
        return out
    except Exception as e:  # The caller then reports the file as MISSING.
        print(
            "NOT BUILT {}  ({}: {})".format(out, type(e).__name__, str(e).splitlines()[0][:200] if str(e) else ""),
            file=stream,
        )
        return None
    finally:
        if private:
            # Ignore errors, since removal can fail on NFS while a file is open.
            shutil.rmtree(private, ignore_errors=True)


def pinned_files(pins: dict) -> List[Tuple[str, str, int]]:
    out = []
    for sub, files in pins["weights"].items():
        if sub == ROOT_KEY or not isinstance(files, dict):
            continue
        for name, ent in files.items():
            out.append((os.path.join(sub, name), ent["sha256"], int(ent.get("size_bytes") or 0)))
    return sorted(out)


def check(root: str, tree: Optional[str] = None, stream=None) -> Dict[str, dict]:
    """Check each pinned file under `root`, print its status, and return the results."""
    stream = stream or sys.stdout
    gate = pin_gate(tree)
    pins = gate.read_pins(os.path.join(tree or stack.tree_home(), PINS_RELPATH))
    result = {}
    build_missing(root, pinned_files(pins), gate, stream)
    for rel, want, size in pinned_files(pins):
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            result[rel] = {"status": "MISSING", "want": want, "have": None, "path": path}
            print(
                "MISSING   {}  ({}; {} bytes expected)".format(
                    path, ORIGIN.get(os.path.basename(rel), "source unknown"), size
                ),
                file=stream,
            )
            continue
        if not is_steady(path):
            result[rel] = {"status": "UNCHECKED", "want": want, "have": None, "path": path}
            print(
                "UNCHECKED {}  (cannot be verified through this symbolic link; use a regular copy of the file)".format(
                    path
                ),
                file=stream,
            )
            continue
        have = gate.sha256_file(path)
        if have == want:
            result[rel] = {"status": "ok", "want": want, "have": have, "path": path}
            print("ok        {}  sha256 {}".format(path, have), file=stream)
        else:
            result[rel] = {"status": "MISMATCH", "want": want, "have": have, "path": path}
            print(
                "MISMATCH  {}  sha256 {} differs from the expected {} (the file was kept)".format(path, have, want),
                file=stream,
            )
    return result


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m chrombpnet_opt.weights DIR   (DIR is the folder that contains GM12878_ATAC/fold_0)",
            file=sys.stderr,
        )
        return 2
    root = os.path.abspath(argv[0])  # Don't resolve symlinks, so files are hashed at the path they are loaded from.
    if os.path.isdir(argv[0]) and not (os.path.isdir(root) and os.path.samefile(root, argv[0])):
        print(
            (
                "WEIGHTS FAILED: {} has '..' after a symbolic link, so Keras would look in another folder. "
                "Give a path without '..'."
            ).format(argv[0]),
            file=sys.stderr,
        )
        return 1
    if not os.path.isdir(root):
        print(
            "WEIGHTS FAILED: {} is not a directory. Give the folder that contains GM12878_ATAC/fold_0.".format(root),
            file=sys.stderr,
        )
        return 1
    result = check(root)
    bad = sorted(rel for rel, r in result.items() if r["status"] != "ok")
    if bad:
        print(
            "WEIGHTS FAILED: {}/{} files in {} are missing or could not be verified: {}. Nothing was deleted.".format(
                len(bad), len(result), root, ", ".join(bad)
            ),
            file=sys.stderr,
        )
        return 1
    print(
        "WEIGHTS OK: {n}/{n} verified in {root}. To use them, run: export CHROMBPNET_OPT_WEIGHTS={root}".format(
            n=len(result), root=shlex.quote(root)
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
