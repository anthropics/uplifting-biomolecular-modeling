"""Parse upstream's Hydra arguments and find requests the optimized modes cannot run."""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

CONFIG_NAME_FLAGS = ("--config-name", "-cn")
# Hydra's command-line flags, mapped to whether each takes a value.
HYDRA_FLAGS = {
    "--config-name": True,
    "-cn": True,
    "--config-path": True,
    "-cp": True,
    "--config-dir": True,
    "-cd": True,
    "--cfg": True,
    "-c": True,
    "--package": True,
    "-p": True,
    "--experimental-rerun": True,
    "--resolve": False,
    "--run": False,
    "-r": False,
    "--multirun": False,
    "-m": False,
    "--shell-completion": False,
    "-sc": False,
    "--hydra-help": False,
    "--info": False,
    "-i": False,
}
INFO_WORDS = ("all", "config", "defaults", "defaults-tree", "plugins", "searchpath")
STOCK_CONFIG = "base"

# Features the optimized modes do not support: key -> feature.
REFUSED_SWITCHES = {
    "inference.symmetry": "symmetric oligomers",
    "inference.cyclic": "cyclic peptides",
    "inference.empty_cache_per_design": "emptying the CUDA cache per design",
    "logging.inputs": "logging the model's inputs",
    "scaffoldguided.scaffoldguided": "fold-conditioned design",
    "contigmap.inpaint_seq": "sequence inpainting",
    "contigmap.provide_seq": "sequence inpainting",
    "contigmap.inpaint_str": "structure inpainting",
}
# As in upstream, these options are off when falsy.
BOOLEAN_SWITCHES = (
    "inference.cyclic",
    "inference.empty_cache_per_design",
    "logging.inputs",
    "scaffoldguided.scaffoldguided",
)
BOOL_OFF_WORDS = ("false", "0", "null", "")
NULL_WORDS = ("null",)
REFUSED_VALUES = {
    "inference.model_runner": ("SelfConditioning",),
}
# Key prefix -> feature.
REFUSED_GROUPS = {
    "model.": "changes to the network's architecture",
    "preprocess.": "changes to the network's inputs",
    "diffuser.": "changes to the noise schedule",
    "hydra.": "Hydra's run settings",
}
SERVED_IN_GROUPS = ("diffuser.partial_T",)
# Defaults for target keys, as in stock/src/config/inference/base.yaml:3-12.
TARGET_DEFAULTS = {
    "inference.num_designs": 10,
    "inference.design_startnum": 0,
    "inference.output_prefix": "samples/design",
}
TRUE_WORDS, FALSE_WORDS = ("true", "1", "yes", "on"), ("false", "0", "no", "off", "null", "none", "")
_OV = re.compile(r"^(\+\+|\+|~)?([A-Za-z_][\w.\-/@]*)(?:=(.*))?$", re.S)


@dataclass
class UpstreamArgs:
    """Argument list split into Hydra flags, overrides and stray tokens."""

    argv: List[str]
    overrides: List[Tuple[str, str, str]] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    config_name: Optional[str] = None
    config_path: str = "../config/inference"
    stray: List[str] = field(default_factory=list)

    def typed(self) -> Dict[str, str]:
        return {k: v for p, k, v in self.overrides if p in ("", "++")}

    def compose_tokens(self) -> List[str]:
        return [t for kind, toks in tokens(self.argv) if kind == "override" for t in toks]

    def value(self, key: str, default=None):
        return self.typed().get(key, default)


def tokens(argv: List[str]) -> List[Tuple[str, List[str]]]:
    """Split argv into (kind, tokens), with kind "flag", "override" or "stray"."""
    out, i = [], 0
    while i < len(argv):
        t = argv[i]
        name = t.split("=", 1)[0]
        if t.startswith("-"):
            takes = HYDRA_FLAGS.get(name, False) and "=" not in t and i + 1 < len(argv)
            optional = name in ("--info", "-i") and i + 1 < len(argv) and argv[i + 1] in INFO_WORDS
            if takes or optional:
                out.append(("flag", [t, argv[i + 1]]))
                i += 2
                continue
            out.append(("flag" if name in HYDRA_FLAGS else "stray", [t]))
        else:
            m = _OV.match(t)
            out.append(("override", [t]) if m and (m.group(3) is not None or m.group(1) == "~") else ("stray", [t]))
        i += 1
    return out


def parse(argv: List[str]) -> UpstreamArgs:
    ua = UpstreamArgs(argv=list(argv))
    for kind, toks in tokens(argv):
        if kind == "flag":
            ua.flags.append(" ".join(toks))
            name = toks[0].split("=", 1)[0]
            if name in CONFIG_NAME_FLAGS:
                ua.config_name = toks[1] if len(toks) > 1 else (toks[0].split("=", 1)[1] if "=" in toks[0] else None)
            if name in ("--config-path", "-cp"):
                ua.config_path = toks[1] if len(toks) > 1 else toks[0].partition("=")[2]
        elif kind == "override":
            m = _OV.match(toks[0])
            ua.overrides.append((m.group(1) or "", m.group(2), m.group(3)))
        else:
            ua.stray.extend(toks)
    return ua


def split_hydra_flags(argv: List[str]) -> Tuple[List[str], List[str]]:
    flags, rest = [], []
    for kind, toks in tokens(argv):
        (flags if kind == "flag" else rest).extend(toks)
    return flags, rest


def as_bool(v, default: bool) -> bool:
    if v is None:
        return default
    s = str(v).strip().lower()
    if s in TRUE_WORDS:
        return True
    if s in FALSE_WORDS:
        return False
    return default


def as_int(v, default: int) -> int:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


def switched_on(key: str, value: Optional[str]) -> bool:
    """Return whether `value` enables `key`, as upstream would read it."""
    s = "" if value is None else str(value).strip().lower()
    return s not in (BOOL_OFF_WORDS if key in BOOLEAN_SWITCHES else NULL_WORDS)


def flag_parts(flag: str) -> Tuple[str, Optional[str]]:
    name, sep, value = flag.partition(" ")
    if sep:
        return name, value
    name, sep, value = flag.partition("=")
    return name, (value if sep else None)


def is_override(token: str) -> bool:
    return not token.startswith("-") and tokens([token])[0][0] == "override"


def refused(ua: UpstreamArgs) -> List[str]:
    """Return why the optimized modes cannot run these arguments, or an empty list if they can."""
    why = []
    for f in ua.flags:
        name, value = flag_parts(f)
        if name in CONFIG_NAME_FLAGS:
            if value is None:
                why.append(f"Hydra flag [{f}] without a value")
            elif value != STOCK_CONFIG:
                why.append(f"the config file {value}.yaml [{f}]")
        else:
            why.append(f"Hydra flag [{f}]")
    seen = set()
    for p, k, v in ua.overrides:
        r = _refused_key(p, k, v)
        if r and r not in seen:
            seen.add(r)
            why.append(r)
    if ua.stray:
        why.append(f"argument{'s' if len(ua.stray) > 1 else ''} {ua.stray!r} (expected KEY=VALUE or a Hydra flag)")
    return why


def _refused_key(prefix: str, key: str, value: Optional[str]) -> Optional[str]:
    token = f"{prefix}{key}" + (f"={value}" if value is not None else "")
    if prefix == "~":
        return None
    if key in REFUSED_SWITCHES:
        if switched_on(key, value):
            return f"{REFUSED_SWITCHES[key]} [{token}]"
        return None
    if key in REFUSED_VALUES:
        return None if str(value).strip() in REFUSED_VALUES[key] else f"this value [{token}]"
    if key in SERVED_IN_GROUPS:
        return None
    for group, feature in REFUSED_GROUPS.items():
        if key.startswith(group):
            return f"{feature} [{token}]"
    return None


def refused_config(ua: UpstreamArgs, conf, packed: bool = False) -> List[str]:
    """Like `refused()`, but check the configuration that Hydra composed.

    This catches values that `parse()` does not see, such as those from config files or interpolations.
    """

    def value(key: str) -> str:
        group, name = key.split(".")
        return "null" if conf[group].get(name) is None else str(conf[group][name])

    # Only these settings would make the optimized modes fail or give wrong designs.
    keys = ["inference.symmetry", "inference.cyclic"]
    if packed:  # With fold conditioning, the workers could repeat each other's designs.
        keys.append("scaffoldguided.scaffoldguided")
    if packed or value("inference.model_runner") != "ScaffoldedSampler":
        keys.append("inference.model_runner")
    why = [_refused_key("", key, value(key)) for key in keys]
    why += [_not_plain(key, value(key)) for key, read in output_settings(ua).items() if value(key) != str(read)]
    return [reason for reason in why if reason]


def _not_plain(key: str, value: str) -> str:
    kind = "path" if isinstance(TARGET_DEFAULTS[key], str) else "whole number"
    return f"this value [{key}={value}]: pass it on the command line as a plain {kind}"


def _unquoted(value: str) -> str:
    quote = value[0]
    return value[1:-1].replace("\\" + quote, quote) if quote in "'\"" else value


def output_settings(ua: UpstreamArgs) -> dict:
    return {
        key: as_int(ua.value(key), default) if isinstance(default, int) else _unquoted(ua.value(key) or default)
        for key, default in TARGET_DEFAULTS.items()
    }


def existing_indices(prefix: str) -> List[int]:
    """Return design indices already written at `prefix`, repeating upstream's scan from run_inference.py:58-69."""
    out = []
    for e in glob.glob(glob.escape(prefix) + "*.pdb"):
        m = re.match(r".*_(\d+)\.pdb$", e)
        if m:
            out.append(int(m.group(1)))
    return sorted(set(out))


@dataclass
class Target:
    prefix: str
    pdb: str
    contigs: str
    hotspots: str
    startnum: int  # First design index, with -1 resolved as in run_inference.py:57-69.
    num_designs: int
    ckpt_override: Optional[str]

    @property
    def name(self) -> str:
        return os.path.basename(self.prefix) or "design"


def target(ua: UpstreamArgs, cwd: Optional[str] = None) -> Target:
    """Build a Target from the overrides, applying upstream's defaults."""
    cwd = cwd or os.getcwd()
    prefix = output_settings(ua)["inference.output_prefix"]
    prefix = prefix if os.path.isabs(prefix) else os.path.join(cwd, prefix)
    n = as_int(ua.value("inference.num_designs"), TARGET_DEFAULTS["inference.num_designs"])
    start = as_int(ua.value("inference.design_startnum"), TARGET_DEFAULTS["inference.design_startnum"])
    if start == -1:
        on_disk = existing_indices(prefix)
        start = (max(on_disk) + 1) if on_disk else 0
    return Target(
        prefix=prefix,
        pdb=ua.value("inference.input_pdb") or "null",
        contigs=ua.value("contigmap.contigs") or "null",
        hotspots=ua.value("ppi.hotspot_res") or "null",
        startnum=start,
        num_designs=n,
        ckpt_override=ua.value("inference.ckpt_override_path"),
    )
