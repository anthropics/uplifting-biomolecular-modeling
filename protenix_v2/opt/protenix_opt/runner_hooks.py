"""Hook into the Protenix runner to record failed items and optionally lift its n_token limit."""

from __future__ import annotations

import os
import sys

import logging
import re

ENV_GUARD = "PTX_GUARD_LIFT"
TARGET = "runner.inference"
FUNC = "update_inference_configs"
GUARD_TOKENS = 2560  # Upstream's protenix-v2 n_token limit.
GUARD_MARK = "+guard-lifted"
_STATE = {
    "guard_lift": False,
    "patched": False,
    "guard_lifted_items": 0,
    "sampler_fp32_items": 0,
    "max_n_token": 0,
    "finder": None,
    "failures": [],
    "handler": None,
    "listeners": [],
}


def add_item_listener(fn) -> None:
    """Register `fn(n_token)` to run once per item and seed."""
    ls = _STATE.setdefault("listeners", [])
    if fn not in ls:
        ls.append(fn)


def guard_lift_from_env(environ=None) -> bool:
    """Return whether PTX_GUARD_LIFT asks to lift the n_token guard."""
    v = (environ if environ is not None else os.environ).get(ENV_GUARD)
    if v in (None, "", "0"):
        return False
    if v != "1":
        raise ValueError(f"{ENV_GUARD}={v!r}: expected 1 (remove the Protenix token limit) or unset")
    return True


def _patch(module) -> None:
    orig = getattr(module, FUNC)
    if getattr(orig, "_ptx_runner_hooks", False):
        return

    def update_inference_configs(configs, n_token, _orig=orig):
        _STATE["max_n_token"] = max(_STATE["max_n_token"], int(n_token))
        for fn in list(_STATE.get("listeners") or ()):
            fn(int(n_token))
        lifted = (
            _STATE["guard_lift"]
            and int(n_token) > GUARD_TOKENS
            and getattr(configs, "model_name", None) == "protenix-v2"
        )
        if lifted:
            print(
                f"[protenix-opt] WARNING: this input has {int(n_token):,} tokens. Protenix v2 officially supports up "
                "to 2,560, so don't rely on its confidence scores.",
                file=sys.stderr,
                flush=True,
            )
            name = configs.model_name
            configs.model_name = name + GUARD_MARK  # Upstream's n_token assertion is keyed on the model name.
            try:
                cfg = _orig(configs, n_token)
            finally:
                configs.model_name = name
            _STATE["guard_lifted_items"] += 1
            # Keep diffusion sampling in fp32, as upstream does below the n_token limit.
            if not cfg.skip_amp.sample_diffusion:
                cfg.skip_amp.sample_diffusion = True
                _STATE["sampler_fp32_items"] += 1
        else:
            cfg = _orig(configs, n_token)
        return cfg

    update_inference_configs._ptx_runner_hooks = True
    update_inference_configs.__wrapped__ = orig
    setattr(module, FUNC, update_inference_configs)
    _STATE["patched"] = True


class _FailureHandler(logging.Handler):
    """Record the runner's per-item failure log lines, classed by cause."""

    LINE = re.compile(r"\[Rank \d+\]\s+(?P<item>[^\n]+?)\s+failed:\s*(?P<text>.*)", re.S)
    DATA_ERROR = re.compile(r"Data error for (?P<item>.+?): (?P<text>.*)", re.S)
    # The text is a dict of the input files that failed.
    FILE_ERROR = re.compile(r"(?P<item>Run inference) failed: (?P<text>.*)", re.S)
    LOADER_ERROR = re.compile(r"(?P<item>Dataloader) initialization failed: (?P<text>.*)", re.S)

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return
        if failure := self.parse(msg):
            _STATE["failures"].append(failure)

    @staticmethod
    def parse(msg):
        m = (
            _FailureHandler.LINE.search(msg)
            or _FailureHandler.DATA_ERROR.search(msg)
            or _FailureHandler.FILE_ERROR.search(msg)
            or _FailureHandler.LOADER_ERROR.search(msg)
        )
        # Skip success lines, whose output path may contain " failed:".
        if not m or "] succeeded. Model forward time" in msg:
            return None
        text = m.group("text").strip()
        cls = (
            "OOM"
            if re.search(r"out of memory|OutOfMemoryError|CUDA error: out of memory", text, re.I)
            else "refused"
            if text.startswith("refused:")
            else "other"
        )
        if m.re is _FailureHandler.FILE_ERROR:
            files = [path for _, path in re.findall(r"""(?:^\{|['"], )(['"])((?:(?!\1).)+\.json)\1: """, text)]
            return {"item": "+".join(files[:10]), "reason_class": "file", "text": text[:400], "files": files}
        return {"item": m.group("item"), "reason_class": cls, "text": text[:400]}


def logged_failures(log_path: str) -> list:
    """Parse failure records from a runner log file, one per failed item."""
    with open(log_path, encoding="utf-8", errors="replace") as log:
        found = filter(None, map(_FailureHandler.parse, log))
        # Keep an entry that has no sequences apart from a real input of the same name.
        return list({(f["item"], f["text"].startswith("'sequences'")): f for f in found}.values())


def install_failure_record() -> None:
    log = logging.getLogger(TARGET)
    have = [h for h in log.handlers if isinstance(h, _FailureHandler)]
    if have:
        _STATE["handler"] = have[0]
        return
    _STATE["handler"] = _FailureHandler(level=logging.WARNING)
    log.addHandler(_STATE["handler"])
    # Input file failures are logged to this logger.
    logging.getLogger("runner.batch_inference").addHandler(_STATE["handler"])


def failures() -> list:
    return list(_STATE["failures"])


class PostImportFinder:
    """Run `on_import(module)` right after `target` is first imported."""

    def __init__(self, target: str = TARGET, on_import=None):
        self.target = target
        self.on_import = on_import if on_import is not None else _patch

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.target:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module
        me = self

        def exec_module(module, _orig=orig):
            _orig(module)
            try:
                me.on_import(module)
            finally:
                try:
                    sys.meta_path.remove(me)
                except ValueError:
                    pass

        spec.loader.exec_module = exec_module
        return spec


_PostImportFinder = PostImportFinder


def install(guard_lift: bool = False) -> list:
    _STATE["guard_lift"] = _STATE["guard_lift"] or guard_lift
    mod = sys.modules.get(TARGET)
    if mod is not None:
        _patch(mod)
        how = "patched"
    else:
        if _STATE["finder"] is None:
            _STATE["finder"] = _PostImportFinder()
            sys.meta_path.insert(0, _STATE["finder"])
        how = "armed"
    return [f"GUARD_LIFT:1({how})"] if guard_lift else []


def state() -> dict:
    return {
        "guard_lift": _STATE["guard_lift"],
        "patched": _STATE["patched"],
        "guard_lifted_items": _STATE["guard_lifted_items"],
        "sampler_fp32_items": _STATE["sampler_fp32_items"],
        "max_n_token": _STATE["max_n_token"],
        "failures": failures(),
    }
