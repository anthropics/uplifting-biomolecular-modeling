# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Report problems in the input PDB, and changes to upstream code that this mode could ignore."""

import contextlib
import functools
import inspect
import os
import re
import sys
import traceback

from torch.nn.modules import module as torch_module

from rfdiffusion1_opt.report import PREFIX

REPLACED = (
    "RoseTTAFoldModel.py", "Embeddings.py", "Track_module.py", "Attention_module.py", "util_module.py", "util.py",
    "kinematics.py", "diffusion.py", "inference/utils.py", "inference/model_runners.py", "SE3_network.py",
)
WRAPPERS = (
    "rfd_fastpath", "rfd_prep", "rfd_se3fast", "rfdiffusion1_opt", "contextlib", "dataclasses", "reprlib", "torch",
)
# Upstream code that our own copies stand in for, that rfd_fastpath overwrites, and that fast mode's SE(3) layer skips.
COPIED = {"RoseTTAFoldModule.forward", "IterativeSimulator.forward"}
OVERWRITTEN = {"PositionalEncoding2D.forward", "MSAPairStr2MSA.forward", "get_seqsep", "make_full_graph", "rbf"}
SKIPPED_BY_FAST = {"Str2Str.forward", "SE3TransformerWrapper.forward", "make_full_graph", "make_topk_graph"}


@functools.cache
def show_once(text):
    print(f"{PREFIX} {text}", flush=True)


def of_missing_atoms(sampler):
    # Best effort, since users may edit contigs.py.
    with contextlib.suppress(Exception):
        pdb = sampler.contig_map.parsed_pdb
        whole = pdb.get("mask_27", pdb.get("mask"))[:, :3].all(1).tolist()
        used = range(len(whole)) if sampler.diffuser_conf.partial_T else sampler.contig_map.ref_idx0
        if names := ["%s%d" % pdb["pdb_idx"][i] for i in used if not whole[i]]:
            show_once(
                f"WARNING: the input lacks the N or C atom of {', '.join(names[:8])}{' and more' * (len(names) > 8)}. "
                "Add the atoms, or leave those residues out."
            )


def replaced_code():
    """Return the names of upstream functions, methods and classes that user code replaced."""

    def foreign(top, code):
        origin = getattr(code, "__globals__", {}).get("__name__") or getattr(code, "__module__", None) or ""
        return (
            not (top in defined.get(origin, ()) or origin.split(".")[0] in WRAPPERS)
            or hasattr(code, "__wrapped__")
            and foreign(top, code.__wrapped__)
        )

    names, found = ["rfdiffusion." + file[:-3].replace("/", ".") for file in (*REPLACED, "inference/symmetry.py")], []
    with contextlib.suppress(Exception):  # Unusual user-edited code must not stop the run.
        defined = {
            name: re.findall(r"^(?:def|class) (\w+)", inspect.getsource(sys.modules[name]), re.M) for name in names
        }
        anywhere = set().union(*defined.values())
        for name, thing in (
            item for module in names for item in vars(sys.modules[module]).items() if item[0] in anywhere
        ):
            found += [
                (name, thing),
                *((f"{name}.{key}", member) for key, member in (vars(thing).items() if inspect.isclass(thing) else ())),
            ]
        return sorted({name for name, code in found if callable(code) and foreign(name.split(".")[0], code)})
    return []


def refuse(name):
    """Exit so that the job can run in mode `off`, or only warn if that mode can't run."""
    if sys.argv[-2:] == ["--tag", "warm"]:  # That command's designs only fill the caches.
        return
    if "KIT_OFF_REFUSES" not in os.environ:
        sys.exit(f"{PREFIX} REFUSED: this mode does not support your code's change to {name}. Use --mode off.")
    show_once(f"WARNING: this mode may ignore your code's change to {name}. Run RFdiffusion's own script instead.")


def stop_if_ignored(overwritten=(), model=None):
    """Refuse any change by user code that this mode would ignore."""
    from rfdiffusion.RoseTTAFoldModel import RoseTTAFoldModule
    from rfdiffusion.Track_module import Str2Str

    fast = getattr(Str2Str.forward, "__globals__", {}).get("__name__") == "rfd_se3fast"
    for name in sorted({*COPIED, *overwritten, *(SKIPPED_BY_FAST if fast else ())} & set(replaced_code())):
        refuse(name)
    if model:
        forward = getattr(model, "_fg_orig_forward", model.forward)
        logs_inputs = getattr(forward, "__module__", "") == "rfdiffusion.model_input_logger"  # Upstream's own wrapper.
        if not logs_inputs and getattr(forward, "__func__", None) is not RoseTTAFoldModule.forward:
            refuse("the network's forward")
        everywhere = torch_module._global_forward_hooks or torch_module._global_forward_pre_hooks
        if everywhere or any(map(has_hooks, list(model.modules())[1:])):
            refuse("the network's hooks")


def is_upstream_step(code):
    return bool(code) and code.co_name == "sample_step" and code.co_filename.endswith("/inference/model_runners.py")


def only_from_upstream_step(*_):
    """Refuse a call of the network from a user's own step, which may need more than the optimizations compute."""
    if not any(is_upstream_step(frame.f_code) for frame, _ in traceback.walk_stack(sys._getframe())):
        refuse("sample_step")
    may_ignore("SelfConditioning.sample_step")  # For example, rfd_prep reads the hotspots only once per design.


def has_hooks(layer):
    return bool(layer._forward_hooks or layer._forward_pre_hooks or "forward" in vars(layer))


def frozen_state(model):
    """Return the layers' settings, which CUDA graphs freeze, and the versions of the weights that fast mode copies."""
    return [
        (has_hooks(layer), [v for v in vars(layer).values() if type(v) in (bool, int, float)])
        + tuple(p._version for p in layer._parameters.values() if "rfd_se3fast" in sys.modules and p is not None)
        for layer in list(model.modules())[1:]
    ]


def of_changed_layers(model, state):
    if state and frozen_state(model) != state:
        show_once(
            "WARNING: your code changed the network during the run. This mode may ignore the change, so use --mode off."
        )


def may_ignore(name):
    show_once(f"WARNING: your code replaced RFdiffusion's {name}. This mode may ignore the change, so use --mode off.")


def of_replaced_code():
    for name in replaced_code():
        may_ignore(name)
