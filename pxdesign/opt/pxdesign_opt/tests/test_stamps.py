"""Tests for the kit's log line format and LayerNorm detection."""

import re
import types

import pytest

from pxdesign_opt import stamps

# Log prefix from `report.PREFIX`, or `stock_infer.PREFIX` in mode `off`.
_P = r"^\[(?P<tag>pxdesign-opt(?: stock)?)\] "
KERNELS_RE = re.compile(
    _P
    + r"KERNELS torch=(?P<torch>\S+) cuda=(?P<cuda>\S+) tf32_matmul=(?P<tf32_matmul>True|False|n/a) tf32_cudnn=(?P<tf32_cudnn>True|False|n/a) "
    r"alloc_conf=(?P<alloc_conf>\S+) layernorm=(?P<layernorm>fused|plain) deepspeed=(?P<deepspeed>\S+) ds4sci_evo_attention=(?P<ds4sci_evo_attention>on|off) "
    r"flash_attn=(?P<flash_attn>yes|no) cuequivariance=(?P<cuequivariance>yes|no) xformers=(?P<xformers>yes|no) compile=(?P<compile>\S+) source=(?P<source>process|caller_process|metadata)$"
)


def test_batch_facts_and_kv():
    assert stamps.batch_facts(20, "20", 1, 2) == {
        "n_sample": 20,
        "chunk": 20,
        "batch": 20,
        "tasks": 1,
        "seeds": 2,
        "expected_designs": 40,
    }
    assert stamps.batch_facts(5, None, 3, 2) == {
        "n_sample": 5,
        "chunk": None,
        "batch": 5,
        "tasks": 3,
        "seeds": 2,
        "expected_designs": 30,
    }
    assert stamps.batch_facts(5, 10, 1, 1)["batch"] == 5 and stamps.batch_facts(5, "none", 1, 1)["chunk"] is None
    assert stamps.kv(a=None, b="", c=True, d=[1, 2], e="x y") == "a=none b=none c=True d=1,2 e=x_y"


def test_layernorm_classes_verbatim(tree):
    """Check the LayerNorm class names and how primitives.py:49-51 reads `LAYERNORM_TYPE`."""
    import os

    prim = open(
        os.path.join(tree, "stock", "src", "Protenix", "protenix", "openfold_local", "model", "primitives.py")
    ).read()
    ln = open(os.path.join(tree, "stock", "src", "Protenix", "protenix", "model", "layer_norm", "layer_norm.py")).read()
    assert (
        "class OpenFoldLayerNorm(nn.Module):" in prim
        and stamps.PLAIN_CLASS == "protenix.openfold_local.model.primitives.OpenFoldLayerNorm"
    )
    assert (
        "class FusedLayerNorm(torch.nn.Module):" in ln
        and stamps.FUSED_CLASS == "protenix.model.layer_norm.layer_norm.FusedLayerNorm"
    )
    assert 'fastln_is_installed = os.getenv("LAYERNORM_TYPE", None) == "fast_layernorm"' in prim
    assert stamps.layernorm_of_env({"LAYERNORM_TYPE": "fast_layernorm"}) == (
        "fused",
        stamps.FUSED_CLASS,
        "fast_layernorm",
    )
    assert stamps.layernorm_of_env({}) == ("plain", stamps.PLAIN_CLASS, None)
    assert stamps.layernorm_of_env({"LAYERNORM_TYPE": "torch"}) == ("plain", stamps.PLAIN_CLASS, "torch")


def test_layernorm_of_model_reads_the_built_class():
    class _M:
        def __init__(self, *kids):
            self._kids = kids

        def children(self):
            return iter(self._kids)

        def modules(self):
            yield self
            for k in self._kids:
                yield from k.modules()

    Fused = type("FusedLayerNorm", (_M,), {"__module__": "protenix.model.layer_norm.layer_norm"})
    Plain = type("OpenFoldLayerNorm", (_M,), {"__module__": "protenix.openfold_local.model.primitives"})
    Adaptive = type("AdaptiveLayerNorm", (_M,), {"__module__": "protenix.model.modules.primitives"})
    Linear, Root = (
        type("Linear", (_M,), {"__module__": "torch.nn"}),
        type("ProtenixDesign", (_M,), {"__module__": "pxdesign.model.pxdesign"}),
    )
    assert stamps.layernorm_of_model(Root(Linear(), Adaptive(Fused(), Linear()), Plain())) == (
        "fused",
        stamps.FUSED_CLASS,
    )
    assert stamps.layernorm_of_model(Root(Adaptive(Plain(), Linear()), Fused())) == ("plain", stamps.PLAIN_CLASS)
    assert stamps.layernorm_of_model(Root(Linear(), Plain())) == ("plain", stamps.PLAIN_CLASS)
    assert stamps.layernorm_of_model(Root(Linear())) == ("plain", "none")
    assert stamps.layernorm_of_model(Root(Adaptive())) == (
        "plain",
        "protenix.model.modules.primitives.AdaptiveLayerNorm",
    )


def test_kernels_line_grammar_without_torch(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    facts = stamps.kernels_facts(layernorm_kind="plain", ds4sci=False, source="caller_process", environ={})
    assert (
        facts["source"] == "metadata"
        and facts["tf32_matmul"] == "n/a"
        and facts["alloc_conf"] == "unset"
        and facts["compile"] == "off"
    )
    assert KERNELS_RE.match("[pxdesign-opt stock] " + stamps.kernels(facts)), stamps.kernels(facts)
    fake = types.SimpleNamespace(
        __version__="2.3.1+cu121",
        version=types.SimpleNamespace(cuda="12.1"),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=True),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    facts = stamps.kernels_facts(
        layernorm_kind="fused",
        ds4sci=True,
        source="process",
        environ={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )
    line = "[pxdesign-opt] " + stamps.kernels(facts)
    m = KERNELS_RE.match(line)
    assert m and (
        m.group("torch"),
        m.group("cuda"),
        m.group("tf32_matmul"),
        m.group("tf32_cudnn"),
        m.group("alloc_conf"),
        m.group("ds4sci_evo_attention"),
        m.group("source"),
    ) == ("2.3.1+cu121", "12.1", "False", "True", "expandable_segments:True", "on", "process")


def test_option_value_and_truthy():
    assert stamps.option_value(["--sample_diffusion_chunk_size", "5"], "sample_diffusion_chunk_size") == "5"
    assert (
        stamps.option_value(
            ["--infer_setting.sample_diffusion_chunk_size", "7", "--x", "1"], "sample_diffusion_chunk_size"
        )
        == "7"
    )
    assert stamps.option_value(["--N_sample", "5"], "sample_diffusion_chunk_size") is None
    assert stamps.option_value(["--use_deepspeed_evo_attention", "true"], "use_deepspeed_evo_attention") == "true"
    assert (
        stamps.truthy("true")
        and stamps.truthy("True")
        and not stamps.truthy("false")
        and not stamps.truthy(False)
        and stamps.truthy(1)
    )


def test_done_line_matches_its_pattern():
    from pxdesign_opt import report

    done = report.done_line(
        {
            "mode": "exact",
            "n_designs": 10,
            "n_tasks": 1,
            "n_seeds": 2,
            "s_per_design": 4.1,
            "s_per_task": 20.5,
            "load_s": 60.0,
            "wall_s": 101.0,
            "out_dir": "/o",
            "scope": "job",
            "expected": 10,
        }
    )
    assert done.endswith(" out_dir=/o scope=job expected=10") and report.DONE_RE.match(done).group("expected") == "10"
    assert report.DONE_RE.match(done).group("scope") == "job"
    assert report.done_line({"mode": "off"}).endswith(" expected=n/a")


def test_stock_process_modules_are_core_free():
    """Check that stamps.py has no top-level imports of torch, opt_core or upstream."""
    import ast, os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for f in ("stamps.py",):
        treeast = ast.parse(open(os.path.join(here, f)).read())
        top = [n for n in treeast.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = set()
        for n in top:
            names |= (
                {a.name.split(".")[0] for a in n.names}
                if isinstance(n, ast.Import)
                else {(n.module or "").split(".")[0] or "."}
            )
        assert not names & {"opt_core", "torch", "protenix", "pxdesign"}, (f, names)


BAR = "Sampling: 100%|" + "\u2588" * 10 + "| 400/400 [00:10<00:00, 38.21it/s]\r"


def test_fresh_line_rule_after_a_progress_fragment():
    """Check that `emit` starts a new line after a progress bar."""
    import io

    line = "[pxdesign-opt] " + stamps.kernels(
        {
            "torch": "2.3.1+cu121",
            "cuda": "12.1",
            "tf32_matmul": False,
            "tf32_cudnn": True,
            "alloc_conf": stamps.UNSET,
            "layernorm": "fused",
            "deepspeed": "0.15.4",
            "ds4sci_evo_attention": "off",
            "flash_attn": "no",
            "cuequivariance": "no",
            "xformers": "no",
            "compile": "off",
            "source": "process",
        }
    )
    rx = KERNELS_RE
    glued = BAR + line + "\n"
    assert not any(rx.match(p) for p in glued.split("\n"))
    assert any(rx.match(p) for p in re.split(r"[\r\n]", glued))
    buf = io.StringIO()
    buf.write(BAR)
    assert stamps.emit(line, stream=buf) == line
    text = buf.getvalue()
    assert text == BAR + "\n" + line + "\n"
    assert line in text.split("\n") and any(rx.match(p) for p in text.split("\n"))
    assert any(rx.match(p) for p in re.split(r"[\r\n]", text))


def test_every_kit_line_writer_uses_the_fresh_line_rule(capsys):
    import sys
    from pxdesign_opt import report, stock_infer

    facts = stamps.kernels_facts(layernorm_kind="plain", ds4sci=False, source="caller_process", environ={})
    sys.stderr.write(BAR)
    report.log(stamps.kernels(facts))
    sys.stderr.write(BAR)
    report.log_done({"mode": "exact", "n_designs": 10, "n_tasks": 1, "n_seeds": 2, "expected": 10})
    sys.stderr.write(BAR)
    report.log_activation({"active": False, "mode": "off", "reason": "stock"})
    sys.stderr.write(BAR)
    stock_infer.log(stamps.kernels(facts))
    err = capsys.readouterr().err.split("\n")
    assert sum(1 for l in err if KERNELS_RE.match(l)) == 2 and any(
        l.startswith(stock_infer.PREFIX + " KERNELS ") for l in err
    )
    assert any(report.DONE_RE.match(l) for l in err)
    assert any(
        l.startswith(report.PREFIX + " ") and l != report.PREFIX and "KERNELS" not in l and "DONE" not in l for l in err
    )


def test_kernels_tf32_readback_follows_the_cublas_override():
    import os, subprocess, sys

    pytest.importorskip("torch")
    code = (
        "import importlib.util as u; s = u.spec_from_file_location('stamps', %r); m = u.module_from_spec(s); "
        "s.loader.exec_module(m); k = m.kernels_facts(layernorm_kind='fused', ds4sci=False, "
        "source='caller_process'); print(k['tf32_matmul'], k['source'])"
    ) % stamps.__file__
    OVERRIDE = "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
    env = {k: v for k, v in os.environ.items() if k != OVERRIDE}
    run = lambda e: subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=120)  # noqa: E731
    plain, guard = run(env), run(dict(env, **{OVERRIDE: "1"}))
    assert plain.returncode == 0 and guard.returncode == 0, (plain.stderr[-2000:], guard.stderr[-2000:])
    assert plain.stdout.split() == ["False", "caller_process"], plain.stdout
    assert guard.stdout.split() == ["True", "caller_process"], guard.stdout
