"""Tests for run.sh and configs/h100.env."""

import os
import re
import subprocess

from .conftest import run_routes_text


def test_config_is_deployment_only(tree):
    src = open(os.path.join(tree, "configs", "h100.env"), encoding="utf-8").read()
    names = set(re.findall(r"\bexport (\w+)=", src))
    assert names >= {
        "MODEL_OPT",
        "MODEL_OPT_TARGET_GPU",
        "PXDESIGN_CKPT_DIR",
        "PROTENIX_DATA_ROOT_DIR",
        "TORCH_EXTENSIONS_DIR",
        "LAYERNORM_TYPE",
        "MODEL_OPT_STACK_KEY",
    }
    assert not any(n.startswith("PXD_") or n in ("PXDESIGN_OPT", "PXDESIGN_HOIST") for n in names)
    lines = src.splitlines()
    probes = [i for i, l in enumerate(lines) if 'python -c "import pxdesign_opt' in l]
    assert [lines[i].split("||")[0].strip() for i in probes] == [
        'PYTHONSAFEPATH=1 PXDESIGN_OPT= python -c "import pxdesign_opt" 2>/dev/null',
        'PYTHONSAFEPATH=1 python -c "import pxdesign_opt as k; k.core_gate()" >/dev/null',
    ], probes
    assert all("return 3 2>/dev/null || exit 3" in lines[i] for i in probes)
    assert probes[1] < min(i for i, l in enumerate(lines) if "jit_cache_key" in l)
    assert "jit_cache_key" in src and "MODEL_OPT_STACK_KEY" in src
    for var in ("PXDESIGN_CKPT_DIR", "PROTENIX_DATA_ROOT_DIR"):
        line = next(l for l in lines if l.startswith(f"export {var}=${{{var}:-}}; case"))
        assert f"NOT ACTIVE: {var} is not set" in line and "return 3 2>/dev/null || exit 3" in line, line
    for var, cache in (("TORCH_EXTENSIONS_DIR", "torch_extensions"),):
        line = next(l for l in lines if f"export {var}=" in l)
        assert line.startswith(
            'if [ -n "${MODEL_OPT_JIT_ROOT:-}" ]; then export '
            + f"{var}=${{{var}:-$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/{cache}}}; fi"
        ), line
    assert "MODEL_OPT_STATE" not in src


def test_run_sh_shape(tree):
    src = open(os.path.join(tree, "run.sh"), encoding="utf-8").read()
    assert (
        'case "$VERB" in design|check|warm|install) ;; *) usage ;; esac' in src and "exec python -m pxdesign_opt" in src
    )
    assert 'python -I "$HERE/stock/check_pins.py"' in src and "check_pins.py" not in run_routes_text(src)
    lines = src.splitlines()
    probes = [i for i, l in enumerate(lines) if 'python -c "import pxdesign_opt' in l]
    assert [lines[i].split("||")[0].strip() for i in probes] == [
        'PXDESIGN_OPT= python -c "import pxdesign_opt" 2>/dev/null',
        'python -c "import pxdesign_opt as k; k.core_gate()" >/dev/null',
    ], probes
    assert probes[1] < min(
        i for i, l in enumerate(lines) if l.startswith(("source ", "python \"$HERE", "exec python"))
    ), probes
    assert subprocess.run(["bash", "-n", os.path.join(tree, "run.sh")]).returncode == 0
    r = subprocess.run(["bash", os.path.join(tree, "run.sh"), "bogus"], capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run(
        ["bash", os.path.join(tree, "run.sh"), "bogus", "--mode", "exact"], capture_output=True, text=True
    )
    assert r.returncode == 2 and "Usage:" in r.stderr
    r = subprocess.run(
        ["bash", os.path.join(tree, "run.sh"), "check", "--mode", "turbo"], capture_output=True, text=True
    )
    assert r.returncode == 2 and "unknown --mode turbo" in r.stderr
    r = subprocess.run(
        ["bash", os.path.join(tree, "run.sh"), "check", "--mode", "off"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PATH="/nonexistent:" + os.environ["PATH"]),
    )
    assert "no stock arm" not in r.stderr
    r = subprocess.run(
        ["bash", os.path.join(tree, "run.sh"), "check", "--mode", "exact"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PXDESIGN_OPT="off"),
    )
    assert r.returncode == 2 and "disagrees" in r.stderr


def test_the_card_keeps_a_caller_set_layernorm_value(tree):
    """Check that h100.env keeps a caller-set LAYERNORM_TYPE, even an empty one."""
    card = os.path.join(tree, "configs", "h100.env")
    line = next(ln for ln in open(card, encoding="utf-8") if ln.startswith("export LAYERNORM_TYPE="))
    word = line.split()[1]
    assert word == "LAYERNORM_TYPE=${LAYERNORM_TYPE-fast_layernorm}", word
    for preset, expect in (
        (None, "fast_layernorm"),
        ("", ""),
        ("torch", "torch"),
        ("fast_layernorm", "fast_layernorm"),
    ):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        if preset is not None:
            env["LAYERNORM_TYPE"] = preset
        out = subprocess.run(
            ["bash", "-c", f"set -euo pipefail; export {word}; printf %s \"$LAYERNORM_TYPE\""],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert out == expect, (preset, out)
