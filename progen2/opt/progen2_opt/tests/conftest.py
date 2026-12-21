import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(os.path.dirname(HERE))
TREE = os.path.dirname(OPT)

# Stub `stack.pins_gate` to pass.
GATE_OK_PRELUDE = (
    "import progen2_opt.stack as _s; "
    "_s.pins_gate = lambda p: (True, {'have': _s.stack_versions(), 'want': {}, 'mismatch': [], 'files': {}}, None)"
)


@pytest.fixture(scope="session")
def tree():
    return TREE


@pytest.fixture(autouse=True)
def home(monkeypatch):
    """Point `stack.package_home()` at this repository's progen2/opt and return that path."""
    for k in list(os.environ):
        if k.startswith("PROGEN2_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MODEL_OPT_VERBOSE", "1")
    from progen2_opt import stack

    monkeypatch.setattr(stack, "package_home", lambda: OPT)
    stack._STATE.update({"report": None})
    yield OPT


@pytest.fixture
def gate_ok(monkeypatch):
    from progen2_opt import stack

    monkeypatch.setattr(
        stack,
        "pins_gate",
        lambda p: (True, {"have": stack.stack_versions(), "want": {}, "mismatch": [], "files": {}}, None),
    )


@pytest.fixture
def fake_stock(tmp_path):
    """Create a stub upstream ProGen2 checkout with its model module and scripts."""
    d = tmp_path / "stock"
    (d / "models" / "progen").mkdir(parents=True)
    (d / "models" / "__init__.py").write_text("")
    (d / "models" / "progen" / "__init__.py").write_text("")
    (d / "models" / "progen" / "modeling_progen.py").write_text(
        "class ProGenForCausalLM:\n"
        "    def __init__(self):\n"
        "        pass\n"
        "    def to(self, *a, **k):\n"
        "        return self\n"
    )
    body = (
        'from models.progen.modeling_progen import ProGenForCausalLM\n'
        'm = ProGenForCausalLM().to("cuda:0")\n'
        'print("stock main continued")\n'
    )
    for n in ("likelihood.py", "sample.py"):
        (d / n).write_text(body)
    return d


def subprocess_env(extra=None, pythonpath=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROGEN2_")}
    if pythonpath:
        env["PYTHONPATH"] = str(pythonpath)
    env.update(extra or {})
    return env


def run_package(args, extra_env=None, gate_ok=False):
    code = (
        GATE_OK_PRELUDE + "\n" if gate_ok else ""
    ) + "import sys; from progen2_opt.cli import main; sys.exit(main(sys.argv[1:]))"
    r = subprocess.run(
        [sys.executable, "-c", code, *args], env=subprocess_env(extra_env), capture_output=True, text=True
    )
    return r.returncode, r.stdout + r.stderr, r
