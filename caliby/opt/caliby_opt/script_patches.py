# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect user patches that an optimization would ignore."""

import functools
import inspect
import re
import sys
import types
from pathlib import Path

GATE_WORDS = {
    "own_entropy": "a script that has changed estimate_entropy or a PyTorch function that the penalty calls",
    "own_loader": "a script that has replaced protpardelle.sample.load_model",
    "own_pdb_line": "a script that has replaced _bb_pdb_line",
    "own_penalty": "a custom penalty function, which a CUDA graph would not call on every sweep",
    "own_reader": "a script that has replaced get_sd_example or a dataset's __getitem__",
    "own_sampler": "a script that has changed GraphPotts.sample, sample_potts, potts_sample or compute_potts_params",
    "own_writer": "a script that has replaced to_cif_string or a function that it calls",
    "other_sampler": (
        "a sampler other than Caliby's default, such as one that uses the chromatic proposal, a rejection "
        "step or a patched function"
    ),
    "other_allocator": "a process that has replaced PyTorch's GPU memory allocator",
    "large_ensemble": "an ensemble that would use nearly all GPU memory",
    "large_batch": "a batch that would use nearly all GPU memory",
    "no_workers": "a process that cannot start more workers",
}
_OURS = ("atomworks", "biotite", "caliby", "caliby_opt", "chroma", "opt_core", "protpardelle")
_GATES_SAID = set()
_LOADED_WITH = {}
_DEFAULTS = {}


def _defaults(function) -> list:
    return [*(function.__defaults__ or ()), *(function.__kwdefaults__ or {}).values()]


def _has_new_defaults(function) -> bool:
    return function in _DEFAULTS and [*map(id, _defaults(function))] != [*map(id, _DEFAULTS[function])]


def remember(module) -> None:
    loaded = _LOADED_WITH[module.__name__] = {name: value for name, value in vars(module).items() if callable(value)}
    members = [
        member
        for value in loaded.values()
        for member in (vars(value).values() if issubclass(type(value), type) else [value])
    ]
    functions = (
        inspect.unwrap(member)
        for member in members
        if type(member) is types.FunctionType and member.__module__ == module.__name__
    )
    _DEFAULTS.update(
        {
            function: _defaults(function)
            for function in functions
            if inspect.isfunction(function) and _defaults(function)
        }
    )


def replaced(module) -> bool:
    """Return True if user code replaced a public function of this module."""
    return any(
        inspect.isfunction(value) and name[0] != "_" and getattr(sys.modules[module], name, None) is not value
        for name, value in _LOADED_WITH.get(module, {}).items()
    )


def is_shipped(function) -> bool:
    """Return False if user code has replaced or altered this function."""
    # functools.wraps copies __module__, so check __globals__ instead.
    home = getattr(function, "__globals__", {}).get("__name__", "")
    own = type(function) in (types.FunctionType, types.MethodType) and home.startswith(
        ("caliby.", "chroma.", "protpardelle.", "atomworks.", "biotite.", "torch.utils._contextlib")
    )
    return (
        own
        and not _has_new_defaults(getattr(function, "__func__", function))
        and (not hasattr(function, "__wrapped__") or is_shipped(function.__wrapped__))
    )


@functools.cache
def _torch_calls(path) -> list:
    import torch

    owners = {"torch": torch, "F": torch.nn.functional, "functional": torch.nn.functional, "": torch.Tensor}
    found = {
        (owners[owner], name)
        for owner, name in re.findall(r"(torch|F|functional|)\.(\w+)\(", Path(path).read_text("utf-8"))
    }
    return [
        (owner, name)
        for owner, name in found
        if name not in ("load", "to", "cpu", "cuda", "item", "tolist", "numpy")
        and not isinstance(getattr(owner, name, type), type)
    ]


def calls_a_torch_patch(*modules) -> bool:
    import torch

    draw = torch.distributions.categorical.Categorical
    functions = [draw, draw.__init__, getattr(draw, "sample", None), torch.multinomial, torch.autograd.grad]
    functions += (
        torch.overrides._get_current_function_mode_stack()
        + torch.utils._python_dispatch._get_current_dispatch_mode_stack()
    )
    functions += (
        function
        for name, function in vars(torch.Tensor).items()
        if re.fullmatch("__[ir]?(add|sub|mul|truediv|matmul|pow|neg)__", name)
    )
    functions += (
        getattr(owner, name, None)
        for module in modules
        if hasattr(sys.modules.get(module), "__file__")
        for owner, name in _torch_calls(sys.modules[module].__file__)
    )
    homes = {
        getattr(function, "__globals__", {}).get("__name__") or type(function).__module__
        for function in (*functions, *map(inspect.unwrap, functions))
    }
    return any(home.partition(".")[0] not in ("torch", "builtins") for home in homes)


@functools.cache
def _is_users_module(module: str) -> bool:
    """Return whether this module is a script or mock rather than an installed library."""
    package, file = module.partition(".")[0], getattr(sys.modules.get(module), "__file__", None)
    installed = not file or "-packages" in file or package in _OURS or package in sys.stdlib_module_names
    return module in ("__main__", "unittest.mock") or not installed


def _is_users(value) -> bool:
    if type(value) in (classmethod, staticmethod, functools.partial):
        return _is_users(getattr(value, "__func__", None) or value.func)
    if type(value) is types.FunctionType:
        layers = filter(inspect.isfunction, (value, inspect.unwrap(value)))
        return any(_is_users_module(str(layer.__globals__.get("__name__"))) for layer in layers)
    return _is_users_module(str((value if issubclass(type(value), type) else type(value)).__module__))


def patches_in(*packages) -> dict:
    """Return what user code has put into these packages' modules and classes, by name."""
    found = {}
    for name, module in list(sys.modules.items()):
        if module and name.startswith(packages):
            classes = [each for each in vars(module).copy().values() if issubclass(type(each), type)]
            for owner in (module, *(each for each in classes if each.__module__ == name)):
                for key, value in vars(owner).copy().items():  # Another thread may be importing.
                    if _is_users(value):
                        found[f"{owner.__name__}.{key}"] = value
    return found


def warn_of_patches(*packages) -> None:
    """Warn once if user code has patched packages that the kit runs in its own workers."""
    if packages not in _GATES_SAID and (patches := patches_in(*packages)):
        from . import report

        _GATES_SAID.add(packages)
        report.say(
            f"{report.PREFIX} WARNING: Your patch of {min(patches)} may run in the kit's worker processes. If it "
            "keeps state or draws random numbers, use off mode to get the original's behavior."
        )


def own_reader(switch, *functions) -> bool:
    """Return whether the user replaced a structure reader.

    A custom reader may use random numbers or keep state, so it must run on upstream's code path.
    """
    from caliby.eval.eval_utils.inference_dataloader import _EnsembleDataset, _InferenceDataset
    from caliby.eval.eval_utils.seq_des_utils import get_sd_example

    return gated(
        switch,
        None
        if all(
            map(is_shipped, (*functions, get_sd_example, _InferenceDataset.__getitem__, _EnsembleDataset.__getitem__))
        )
        else "own_reader",
    )


def gated(switch, gate) -> bool:
    """Return True if `gate` names a skip reason, reporting it once per optimization."""
    if gate and (switch, gate) not in _GATES_SAID:
        from . import report

        _GATES_SAID.add((switch, gate))
        report.note_gate(switch, gate)
        hint = (
            " If your script makes many short calls to the sampler, it may run faster with caliby_opt.enable('off')."
            if gate == "own_sampler"
            else ""
        )
        report.say(
            f"{report.PREFIX} WARNING: {switch} is skipped for {GATE_WORDS[gate]} (slower; same results).{hint}"
        )
    return bool(gate)
