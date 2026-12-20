"""Tests that each forced fallback is reported as an error, a recorded fallback or an event.

Nothing here imports torch or the kit's optimization modules.
"""

import sys
import types

import pytest

from .. import envproof, evidence as EV, modes, fastkit as FK
from . import _paths as P

from .. import _absent_sdk_stub

STANDIN = {"modal": _absent_sdk_stub}  # Stub module registered as `modal`.
PREFIXES = P.PINS["stock_environment"]["must_be_absent_prefixes"]


class Cfg:
    def __init__(self, trimul, transition, einsum_out_dtype="bf16", checkpoint="ckpt:12"):
        self.trimul, self.transition, self.einsum_out_dtype, self.checkpoint = (
            trimul,
            transition,
            einsum_out_dtype,
            checkpoint,
        )


class Eeg:
    def __init__(self, captures=1, replays=150, eager=0):
        self.stats = dict(captures=captures, replays=replays, eager=eager)
        self.entries = {1: 1}


def pool_stats(slots=2, n_slots=2, **kw):
    return dict(
        dict(
            slots=slots,
            n_slots=n_slots,
            captures=slots,
            recaptures=0,
            replays_fwd=296,
            replays_bwd=296,
            eager=0,
            steps=150,
            active=True,
            pool_bytes=9 * 2**30,
            disabled_reason=None,
        ),
        **kw,
    )


class Model:
    def __init__(self, cfg, eeg, pool, skip=True, kernels=True, grad_calls=48, mode_off=()):
        self._agk_cfg = cfg
        self._esmc = types.SimpleNamespace(_eeg=eeg) if "ef2_esmc_graph" not in mode_off else types.SimpleNamespace()
        self._mode_off = tuple(mode_off)
        self._pool_stats = pool
        sub = lambda: types.SimpleNamespace(_chunk_size=(64 if kernels else None))
        self.folding_trunk = types.SimpleNamespace(
            blocks=[types.SimpleNamespace(tri_mul_out=sub(), tri_mul_in=sub(), pair_transition=sub())]
        )
        if skip:
            self._agk_orig_model_forward = object()
        if kernels:
            self.__dict__["_ef2_trimul_handle"] = types.SimpleNamespace(
                variant="fused", stats={"served": grad_calls, "fallback": 4}
            )
            self.__dict__["_ef2_nosave_handle"] = types.SimpleNamespace(
                on=True,
                word="fast",
                row="v4",
                reason="",
                stats={"served": 0, "inner": 0, "first_pass": 0, "recompute": 0, "refused_calls": 0},
                refused={"tx_sm90a": "no_prebuilt:torch211_cu128_sm90"},
                canary="pass:0.004",
            )
        floor = cfg.checkpoint == "block"
        self._bwd_ckpt = dict(
            {
                "policy": cfg.checkpoint,
                "kept_per_pass": 0 if floor else 12,
                "n_blocks": 24,
                "copies": 2 if pool else 1,
                "kernels": "fused3" if kernels else "stock",
                "forced": False,
                "rule": "floor" if floor else "budget",
                "floor": floor,
            },
            **({"reason": "memory_floor"} if floor else {}),
        )
        self.confidence_head = types.SimpleNamespace(**({"_bc_orig_forward": object()} if kernels else {}))
        if "ef2_lazy_structure" not in mode_off:
            self._els_orig_forward = object()
        if "ef2_pairbias_attn" not in mode_off:
            self._pba_state = types.SimpleNamespace(
                stats={
                    "served": 100,
                    "computed": 5,
                    "unscoped": 0,
                    "fused_calls": 0,
                    "fallback_grad": 0,
                    "fallback_shape": 0,
                },
                variant="hoist",
            )
        if "ef2_sampler_graph" not in mode_off:
            self._sg_state = types.SimpleNamespace(
                stats={"samples": 5, "captures": 5, "replays": 95, "eager": 0, "mismatch": 0, "capture_failed": 0}
            )

    def modules(self):
        return []


class Agk:
    KERNELS_OK = True
    _KD3_OK = True
    _EXP = "libdevice"
    _HAS_BMM_OUT_DTYPE = True

    @staticmethod
    def describe(cfg):
        return f"trimul={cfg.trimul} transition={cfg.transition} ckpt={cfg.checkpoint}"


class Guard:
    def summary(self):
        return {"diffs": 0}


FAKE_LEVERS = {  # Stubs for the modules whose counters evidence.collect_after reads.
    "ef2_stepgraph": {"stats": lambda m: getattr(m, "_pool_stats", None)},
    "ef2_trimul": {},
    "ef2_bwd_ckpt": {},
    "ef2_lazy_structure": {"stats": lambda m: {"deferred": 130, "materialized": 20, "eager": 0}},
    "ef2_pairbias_attn": {},
    "ef2_sampler_graph": {},
    "ef2_esmc_rope": {"handle": lambda h: types.SimpleNamespace(stats={"served": 6, "fallback": {}}, modules=[1] * 80)},
    "ef2_esmc_overlap": {},
    "ef2_loop_prep": {
        "stats": lambda BD: {
            "served": 150,
            "early": 149,
            "late": 1,
            "memo_hits": 20,
            "anchored": 1,
            "mismatch": 0,
            "fallback_anchor": 0,
            "fallback_signature": 0,
            "spliced": 148,
            "splice_off": 0,
        }
    },
    "ef2_loop_pppl": {"stats": lambda BD: {"served": 150, "checked": 150, "first_read": 1}},
    "ef2_fused_ln": {"stats": lambda: {"served": 96, "fallback": {}, "installed": True, "channel_major": False}},
    "ef2_esmc_hoist": {
        "stats": lambda m: None
        if "ef2_esmc_hoist" in getattr(m, "_mode_off", ())
        else {
            "served": 148,
            "full": 2,
            "anchored": 1,
            "captures": 1,
            "replays": 148,
            "entries": 1,
            "fallback": {},
            "off": None,
            "live": "82/199",
        }
    },
    "ef2_t16_transition": {"describe": lambda: t16_describe("on", served=48)},
    "ef2_kd3_gemmswiglu": {"describe": lambda: gsw_describe("on", served=48)},
}


def t16_describe(state, served=0, reason=None, fallback=None):
    kern = (
        {
            "cubin": "2f600bd17b86",
            "cubin_source": "shipped",
            "regs": 168,
            "spill_bytes": 0,
            "smem": 230512,
            "arch": "sm_90a",
            "canary": "pass:102:bitwise:6a3438b92fec:max_abs=0.0312",
        }
        if state == "on"
        else {}
    )
    return {
        "name": "ef2_t16_transition",
        "state": state,
        "reason": reason,
        "reason_text": (f"ef2_t16_transition: NVIDIA A100 is sm_80; the kernel is sm_90a only" if reason else None),
        "version": "transition_cute.1.0",
        "device": "NVIDIA_H100_80GB_HBM3" if state == "on" else "NVIDIA_A100-SXM4-80GB",
        "kernel": kern,
        "served": served,
        "fallback": dict(fallback or {}),
        "packs": 96 if state == "on" else 0,
    }


def gsw_describe(state, served=0, reason=None, fallback=None):
    return {
        "name": "ef2_kd3_gemmswiglu",
        "state": state,
        "reason": reason,
        "reason_text": (f"ef2_kd3_gemmswiglu: no launch entry for this device ({reason})" if reason else None),
        "version": "w12swiglu.1",
        "device": "NVIDIA_A100-SXM4-80GB",
        "cc": "sm_80" if state == "on" else "sm_89",
        "tile": "128x64x64g8w8s3" if state == "on" else None,
        "served": served,
        "fallback": dict(fallback or {}),
        "installed": state == "on",
    }


@pytest.fixture(autouse=True)
def fake_levers(monkeypatch):
    for name, attrs in FAKE_LEVERS.items():
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)


def app_for(mode, n_tokens=195, eeg=None, pool_slots=2):
    kernels = mode != "exact"
    cfg = (
        (Cfg(None, "refround_lean", checkpoint="block") if mode == "big" else Cfg(None, "refround_lean"))
        if kernels
        else Cfg(None, None)
    )
    eeg = eeg or Eeg()
    # Only `exact` and `fast` get a trunk graph pool, up to 256 tokens.
    pool = pool_stats(pool_slots) if n_tokens <= 256 and mode != "big" else None
    moff = FK.mode_off(modes.MODES[mode].kit_switch)
    ms = {
        "ESMFold2-Experimental-Fast": Model(cfg, eeg, pool, kernels=kernels, mode_off=moff),
        "ESMFold2-Experimental-Fast-Cutoff2025": Model(cfg, eeg, pool, kernels=kernels, mode_off=moff),
    }
    for m in ms.values():
        m.set_kernel_backend = m.set_chunk_size = lambda v: None
    lm = types.SimpleNamespace(esmc=types.SimpleNamespace())
    return types.SimpleNamespace(
        inversion_models=ms, hf_critic_models=critics_for(mode), esmc_model=lm, _fast_kit_tokens=n_tokens
    )


def critics_for(mode, n=2):
    """Return critic model stubs with the mode's settings applied."""
    from .test_model_switches import _fork_model

    out = {}
    for i in range(n):
        m = _fork_model(msa_encoder=bool(i))
        m.set_chunk_size(None)
        m.set_kernel_backend("cuequivariance")
        out[f"critic{i}"] = m
    return out


def pppl_ok(_):
    return dict(
        captures=1,
        replays=150,
        eager=3,
        replay_ok=1,
        replay_fail=0,
        pool_gb=[],
        evictions=0,
        disabled_reason="",
        entries=1,
    )


def counter_for(mode, grad_calls=48):
    c = EV.KernelCounter()
    c.block_calls["grad_bf16"] = grad_calls
    c.block_calls["other"] = 4
    if mode != "exact":
        c.calls["transition_refround"] = grad_calls
    return c


# `--mode fast` runs with EF2_FAST_KIT=agk3.
LOG = "2026 binder_design INFO fast kit: agk3, checkpoint policy ckpt:12 for 195 tokens, trunk graph pool 2 slots"
LOG_BY_MODE = {
    "fast": LOG,
    "exact": LOG.replace("agk3", "exact"),
    "big": "2026 binder_design INFO fast kit: big, checkpoint policy block for 195 tokens, trunk graph pool none",
}
BD = types.SimpleNamespace(
    _STATE_GUARD=Guard(),
    _ef2_loop_pppl=object(),
    _ef2_esmc_overlap=types.SimpleNamespace(
        stats={"served": 149, "computed": 150, "fallback": {"no_reference_yet": 1}}
    ),
    _FEATURE_CACHE={},
)


def bd_for(mode):
    """Return module state with the optimizations that `mode` disables left unset."""
    moff = FK.mode_off(modes.MODES[mode].kit_switch)
    return types.SimpleNamespace(
        _STATE_GUARD=BD._STATE_GUARD,
        _ef2_loop_pppl=(BD._ef2_loop_pppl if "ef2_loop_pppl" not in moff else None),
        _ef2_esmc_overlap=(BD._ef2_esmc_overlap if "ef2_esmc_overlap" not in moff else None),
        _FEATURE_CACHE={},
    )


def pppl_for(mode):
    return (lambda _: None) if "ef2_pppl_graph" in FK.mode_off(modes.MODES[mode].kit_switch) else pppl_ok


def collect(mode="fast", **kw):
    app = kw.pop("app", None) or app_for(mode)
    log = kw.pop("log", LOG_BY_MODE[mode])
    return EV.collect_after(
        mode,
        kw.pop("BD", bd_for(mode)),
        app,
        kw.pop("counter", counter_for(mode)),
        log,
        agk=kw.pop("agk", Agk),
        n_tokens=kw.pop("n_tokens", 195),
        pppl_stats_fn=kw.pop("pppl", pppl_for(mode)),
        n_steps=kw.pop("n_steps", 150),
        critic_switches=kw.pop("critic_switches", None),
        user_switches=kw.pop("user", None),
        batch_size=kw.pop("batch_size", 1),
    )


def lever(rep, name):
    return next(l for l in rep["levers"] if l["name"] == name)


def aside_reasons(rep, name):
    return [a["reason"] for a in rep["asides"] if a["name"] == name]


def test_clean_fast_arm_is_applied():
    rep = collect("fast")
    assert (
        rep["applied"] and rep["refusals"] == [] and rep["fallback"] == [] and rep["fastkit_lines"][0]["mode"] == "agk3"
    )


def test_clean_big_arm_is_applied_at_every_size():
    from .. import report as R

    for toks in (195, 431, 900):
        rep = collect(
            "big", app=app_for("big", n_tokens=toks), n_tokens=toks, log=LOG_BY_MODE["big"].replace("195", str(toks))
        )
        assert (
            rep["applied"]
            and rep["refusals"] == []
            and rep["fallback"] == []
            and rep["fastkit_lines"][0] == {"mode": "big", "ckpt": "block", "tokens": str(toks)}
        ), (toks, rep["refusals"])
        assert (
            R.lever_line(lever(rep, "ef2_bwd_ckpt"))
            == "LEVER name=ef2_bwd_ckpt state=on served=static fallback=none policy=block reason=memory_floor "
            "kept_per_pass=0/24 kernels=fused3 copies=1"
            and R.lever_line(lever(rep, "ef2_stepgraph"))
            == "LEVER name=ef2_stepgraph state=off served=static fallback=none rule=never"
        )
        assert (
            FK.BIG_MODE_OFF
            and rep["mode_off"] == list(FK.BIG_MODE_OFF)
            and all(
                R.lever_line(lever(rep, n)) == f"LEVER name={n} state=off served=static fallback=none reason=mode:big"
                for n in FK.BIG_MODE_OFF
            )
        ), [R.lever_line(lever(rep, n)) for n in FK.BIG_MODE_OFF]
        assert ("lm_graphs=none" in R.evidence_line(rep, "big")) == (
            "ef2_pppl_graph" in FK.BIG_MODE_OFF and "ef2_esmc_graph" in FK.BIG_MODE_OFF
        ) and "missing=none" in R.evidence_line(rep, "big")
    engaged = collect("big", app=app_for("fast"), BD=BD, pppl=pppl_ok)
    assert sorted(r.split(":")[0] for r in engaged["refusals"] if "should be off in mode big" in r) == sorted(
        FK.BIG_MODE_OFF
    ), engaged["refusals"]


def test_clean_exact_arm_is_applied():
    rep = collect("exact", log=LOG_BY_MODE["exact"])
    assert rep["applied"] and rep["refusals"] == []


def test_F1_pppl_graph_disabled_stands_aside_by_its_word_and_its_counts_derive_from_the_run():
    from .. import report as R

    rep = collect(
        "fast",
        pppl=lambda _: dict(pppl_ok(None), disabled_reason="capture failed: RuntimeError: x", replays=20, eager=133),
    )
    assert (
        rep["refusals"] == [] and rep["applied"] and aside_reasons(rep, "ef2_pppl_graph") == ["disabled:capture_failed"]
    ), (rep["refusals"], rep["asides"])
    assert (
        lever(rep, "ef2_pppl_graph")["state"] == "on"
        and lever(rep, "ef2_pppl_graph")["extra"]["aside"] == "disabled:capture_failed"
    )
    assert (
        R.lever_line(lever(rep, "ef2_pppl_graph"))
        == "LEVER name=ef2_pppl_graph state=on served=20 fallback=none captures=1 aside=disabled:capture_failed"
    )
    assert rep["fallback"][0].startswith("ef2_pppl_graph fell back: disabled:capture_failed") and R.evidence_line(
        rep, "fast"
    ).startswith("EVIDENCE levers=applied fallback=ef2_pppl_graph missing=none refusals=0 ")
    rep = collect(
        "fast",
        pppl=lambda _: dict(
            pppl_ok(None), disabled_reason="replay != eager at capture", replay_fail=1, replays=0, eager=153
        ),
    )
    assert (
        rep["refusals"] == []
        and R.lever_line(lever(rep, "ef2_pppl_graph"))
        == "LEVER name=ef2_pppl_graph state=stepped_aside served=0 fallback=none captures=1 reason=replay_fail:1"
    )
    rep = collect("fast", pppl=lambda _: dict(pppl_ok(None), eager=4))
    assert (
        any("F1 pseudo-perplexity graph eager calls 4 != 3" in r for r in rep["refusals"])
        and rep["fallback"]
        and not rep["applied"]
        and rep["asides"] == []
    )
    rep = collect("fast", pppl=lambda _: None)
    assert any(r.startswith("F1 the pseudo-perplexity graph is not enabled") for r in rep["refusals"])
    rep = collect("fast", pppl=lambda _: dict(pppl_ok(None), replays=149), n_steps=150)
    assert any("replays 149 != 150 (150 design steps x 1 call(s) per step)" in r for r in rep["refusals"]), rep[
        "refusals"
    ]
    rep = collect("fast", pppl=lambda _: dict(pppl_ok(None), captures=2, replays=150, eager=3), n_steps=150)
    assert any("captures 2 != 1" in r for r in rep["refusals"])
    rep = collect("fast", pppl=pppl_ok, n_steps=150)
    assert rep["applied"] and any(
        e.startswith("F1 pseudo-perplexity graph captures=1 replays=150 eager=3 (expected 1 / 150 / 3: B=1")
        for e in rep["events"]
    ), rep["events"]
    f1 = lambda rep: [r for r in rep["refusals"] if r.startswith("F1 ")]
    rep = collect(
        "fast",
        app=app_for("fast", eeg=Eeg(captures=2), n_tokens=300),
        n_tokens=300,
        log=LOG.replace("195 tokens, trunk graph pool 2 slots", "300 tokens, trunk graph pool none above 256 tokens"),
        pppl=lambda _: dict(pppl_ok(None), eager=6),
        batch_size=2,
    )
    assert (
        f1(rep) == []
        and rep["batch_size"] == 2
        and any("eager=6 (expected 1 / 150 / 6: B=2" in e for e in rep["events"])
    ), (rep["refusals"], rep["events"])
    assert any(
        "F1 pseudo-perplexity graph eager calls 6 != 3" in r
        for r in f1(collect("fast", pppl=lambda _: dict(pppl_ok(None), eager=6), batch_size=2))
    )
    assert (
        not any(r.startswith("F1 ") or r.startswith("F2 ") for r in collect("big")["refusals"])
        and lever(collect("big"), "ef2_pppl_graph")["state"] == "off"
    )
    assert any(
        "F1 pseudo-perplexity graph eager calls 3 != 6" in r
        for r in f1(
            collect(
                "fast",
                app=app_for("fast", eeg=Eeg(captures=2), n_tokens=300),
                n_tokens=300,
                log=LOG.replace(
                    "195 tokens, trunk graph pool 2 slots", "300 tokens, trunk graph pool none above 256 tokens"
                ),
                batch_size=2,
            )
        )
    )
    rep = collect(
        "fast",
        app=app_for("fast", n_tokens=300),
        n_tokens=300,
        log=LOG.replace("195 tokens, trunk graph pool 2 slots", "300 tokens, trunk graph pool none above 256 tokens"),
        pppl=lambda _: dict(pppl_ok(None), captures=2, replays=300),
        batch_size=40,
    )
    assert f1(rep) == [] and any(
        "captures=2 replays=300 eager=3 (expected 2 / 300 / 3: B=40" in e for e in rep["events"]
    ), (rep["refusals"], rep["events"])
    assert any(
        "replays 150 != 300 (150 design steps x 2 call(s) per step)" in r
        for r in f1(collect("fast", pppl=lambda _: dict(pppl_ok(None), captures=2), batch_size=40))
    )
    bd = types.SimpleNamespace(**dict(vars(BD), LM_MASK_PASSES=4, LM_LOSS_BATCH_SIZE=8))
    assert any(
        "x 2 call(s) per step)" in r
        for r in f1(collect("fast", BD=bd, pppl=lambda _: dict(pppl_ok(None), replays=10), batch_size=4))
    )
    app = app_for("fast", eeg=Eeg())
    [setattr(m._esmc, "_eeg", None) for m in app.inversion_models.values()]
    rep = collect(
        "fast",
        app=app,
        BD=types.SimpleNamespace(**dict(vars(BD), _LEVERS_OFF=("ef2_esmc_graph",), _KIT_ASIDE={})),
        pppl=lambda _: dict(pppl_ok(None), eager=40),
    )
    assert not any(r.startswith("F1 ") for r in rep["refusals"]) and any(
        "not checked: no ESMC forward graph" in e for e in rep["events"]
    )


def test_F2_esmc_graph_eager_is_its_word_and_never_replayed_without_a_word_is_refused():
    from .. import report as R

    rep = collect("fast", app=app_for("fast", eeg=Eeg(eager=2)), pppl=lambda _: dict(pppl_ok(None)))
    assert (
        rep["refusals"] == []
        and aside_reasons(rep, "ef2_esmc_graph") == ["eager:2"]
        and R.lever_line(lever(rep, "ef2_esmc_graph"))
        == "LEVER name=ef2_esmc_graph state=on served=150 fallback=eager:2 captures=1 aside=eager:2"
    )
    assert "fallback=ef2_esmc_graph " in R.evidence_line(rep, "fast")
    rep = collect("fast", app=app_for("fast", eeg=Eeg(replays=0, eager=152)))
    assert (
        not any(r.startswith("F2 ") for r in rep["refusals"])
        and R.lever_line(lever(rep, "ef2_esmc_graph"))
        == "LEVER name=ef2_esmc_graph state=stepped_aside served=0 fallback=eager:152 captures=1 reason=eager:152"
    )
    rep = collect("fast", app=app_for("fast", eeg=Eeg(replays=0)))
    assert (
        any(r == "F2 the CUDA graph for the ESMC forward was never used" for r in rep["refusals"])
        and rep["asides"] == []
    )
    app = app_for("fast")
    [setattr(m._esmc, "_eeg", None) for m in app.inversion_models.values()]
    assert "F2 the CUDA graph for the ESMC forward is not enabled" in collect("fast", app=app)["refusals"]


def test_F3_bmm_out_dtype_before_and_after():
    class A(Agk):
        _HAS_BMM_OUT_DTYPE = False

    rep = collect("fast", agk=A)
    assert not any(r.startswith("F3") for r in rep["refusals"]) and any(
        e.startswith("F3 check skipped") for e in rep["events"]
    )
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._agk_cfg = Cfg(None, "refround_lean", einsum_out_dtype="fp32")
    rep = collect("fast", app=app, agk=A)
    assert any(r.startswith("F3 _HAS_BMM_OUT_DTYPE is False") for r in rep["refusals"])

    class Torch:  # Torch stub whose `bmm` rejects the `out_dtype` keyword.
        class cuda:
            class CUDAGraph:
                register_generator_state = None

            @staticmethod
            def is_available():
                return True

        @staticmethod
        def zeros(*a, **k):
            return None

        bfloat16 = "bf16"
        float32 = "f32"

        @staticmethod
        def bmm(a, b, out_dtype=None):
            raise TypeError("bmm() got an unexpected keyword argument 'out_dtype'")

    before = EV.probe_before("fast", agk=Agk, torch=Torch)
    assert (
        before["bmm_out_dtype_supported"] is False
        and before["bmm_out_dtype_probe"] == "cuda"
        and any(e.startswith("F3 this PyTorch version doesn't support torch.bmm(out_dtype=)") for e in before["events"])
        and not before["refusals"]
    )
    Torch.cuda.is_available = staticmethod(lambda: False)
    before = EV.probe_before("fast", agk=Agk, torch=Torch)
    assert before["bmm_out_dtype_probe"] == "none" and before["bmm_out_dtype_supported"] is None


def test_F4_libdevice_and_kd3_before():
    class A(Agk):
        _EXP = "tl.exp"
        _KD3_OK = True

    before = EV.probe_before("fast", agk=A)
    assert before["refusals"] == [] and any(
        "F4 the kernels use this Triton version's exp, 'tl.exp'" in e for e in before["events"]
    )

    class B(Agk):
        _KD3_OK = False
        _EXP = "unavailable: boom"

    before = EV.probe_before("fast", agk=B)
    assert any(r.startswith("F4 transition kernels unavailable") for r in before["refusals"])
    # `exact` mode uses no custom transition kernels, so nothing is rejected.
    assert EV.probe_before("exact", agk=B)["refusals"] == []


def test_F5_F6_env_knobs_stripped_and_proven_absent():
    from .. import launch

    env = launch.arm_env(
        modes.MODES["fast"],
        PREFIXES,
        base={
            "EF2_FAST_KIT_CKPT": "none",
            "EF2_FAST_KIT_GUARD": "restore",
            "EF2_FAST_KIT_PPPL": "0",
            "EF2INV_OPT": "fast",
            "HF_HOME": "/data/hf",
            "PATH": "/bin",
        },
    )
    assert (
        env["EF2_FAST_KIT"] == "agk3"
        and "EF2_FAST_KIT_CKPT" not in env
        and "EF2_FAST_KIT_GUARD" not in env
        and "EF2_FAST_KIT_PPPL" not in env
    )
    assert "EF2INV_OPT" not in env and env["HF_HOME"] == "/data/hf"
    rec = envproof.prove(
        PREFIXES, {"EF2_FAST_KIT": "big"}, arm="big", environ={"EF2_FAST_KIT": "big"}, modules=STANDIN, path=[P.KDIR]
    )
    assert rec["clean"], rec
    rec = envproof.prove(
        PREFIXES,
        {"EF2_FAST_KIT": "big"},
        arm="big",
        environ={"EF2_FAST_KIT": "big", "EF2_FAST_KIT_CKPT": "none"},
        modules=STANDIN,
        path=[P.KDIR],
    )
    assert not rec["clean"] and "EF2_FAST_KIT_CKPT" in rec["forbidden_present"]
    rec = envproof.prove(
        PREFIXES, {"EF2_FAST_KIT": "big"}, arm="big", environ={"EF2_FAST_KIT": "exact"}, modules=STANDIN, path=[P.KDIR]
    )
    assert not rec["clean"] and rec["forbidden_present"] == ["EF2_FAST_KIT=exact!=big"]


def test_F7_second_complex_size_refused():
    rep = collect("fast", app=app_for("fast", n_tokens=209), n_tokens=195)
    assert any(
        r.startswith("F7 the optimizations were set up for 209 tokens, but this design has 195")
        for r in rep["refusals"]
    )


def test_F8_trunk_pool_words_stand_aside_and_a_missing_or_bypassed_pool_is_refused():
    from .. import report as R

    rep = collect("fast", app=app_for("fast", pool_slots=1))
    assert not any(r.startswith("F8") for r in rep["refusals"]) and aside_reasons(rep, "ef2_stepgraph") == [
        "slots:1/2",
        "slots:1/2",
    ]
    assert (
        R.lever_line(lever(rep, "ef2_stepgraph"))
        == "LEVER name=ef2_stepgraph state=on served=296 fallback=none slots=1/2 captures=1 pool_gib=9.0 "
        "rule=<=256 aside=slots:1/2"
    )
    assert rep["applied"] and rep["fallback"] == [
        (
            "ef2_stepgraph fell back: slots:1/2 (ESMFold2-Experimental-Fast: 0 trunk pass(es) ran without CUDA "
            "graphs (no error; 1/2 slots after 150 step(s), recaptures 0)); slots:1/2 "
            "(ESMFold2-Experimental-Fast-Cutoff2025: 0 trunk pass(es) ran without CUDA graphs (no error; 1/2 slots "
            "after 150 step(s), recaptures 0))"
        )
    ], rep["fallback"]
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._pool_stats = None
    rep = collect("fast", app=app)
    assert any("the trunk's CUDA graphs are not enabled" in r for r in rep["refusals"])
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._pool_stats = pool_stats(
            active=False, eager=2, disabled_reason="RuntimeError: capture failed: OOM", replays_fwd=0
        )
    rep = collect("fast", app=app)
    words = " | ".join(rep["refusals"])
    assert "CUDA graphs were bypassed" in words and "disabled" not in words and "eager" not in words, words
    assert (
        aside_reasons(rep, "ef2_stepgraph") == ["disabled:RuntimeError,eager:2"] * 2
        and R.lever_line(lever(rep, "ef2_stepgraph"))
        == "LEVER name=ef2_stepgraph state=stepped_aside served=0 fallback=eager:2 slots=2/2 captures=2 "
        "pool_gib=9.0 rule=<=256 reason=disabled:RuntimeError,eager:2"
    )
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._pool_stats = pool_stats(recaptures=3)
    rep = collect("fast", app=app)
    assert rep["refusals"] == [] and aside_reasons(rep, "ef2_stepgraph") == ["slots:2/2,recaptures:3"] * 2
    big = app_for("fast", n_tokens=431)  # Above POOL_MAX_TOKENS no trunk graph pool is expected.
    assert (
        collect(
            "fast",
            app=big,
            n_tokens=431,
            log=LOG.replace(
                "195 tokens, trunk graph pool 2 slots", "431 tokens, trunk graph pool none above 256 tokens"
            ),
        )["refusals"]
        == []
    )
    for m in big.inversion_models.values():
        m._pool_stats = pool_stats()
    assert any(
        "should not use the trunk's CUDA graphs" in r for r in collect("fast", app=big, n_tokens=431)["refusals"]
    )

    class Torch:
        class cuda:
            class CUDAGraph:
                pass

        bfloat16 = "bf16"
        float32 = "f32"

        @staticmethod
        def zeros(*a, **k):
            return None

        @staticmethod
        def bmm(a, b, out_dtype=None):
            return None

    before = EV.probe_before("exact", agk=Agk, torch=Torch)
    assert any(
        r.startswith("F8 this PyTorch version has no torch.cuda.CUDAGraph.register_generator_state")
        for r in before["refusals"]
    )


def test_F9_kernel_accounting():
    c = counter_for("fast")
    c.calls["transition_refround"] = 40
    rep = collect("fast", counter=c)
    assert any(r.startswith("F9 kernel calls") for r in rep["refusals"]) and rep["kernels"]["applied"] is False
    rep = collect("fast")
    assert rep["kernels"]["applied"] and rep["kernels"]["kernel_calls"] == {
        "trimul_with_residual_frozen": 0,
        "transition_refround": 48,
        "ef2_trimul_fused": 96,
        "ef2_trimul_nosave": 0,
    }
    assert "F9 block calls without gradients or not in bf16, which always use the original code: 4" in rep["events"]
    app = app_for("fast")
    for m in app.inversion_models.values():
        m.__dict__["_ef2_trimul_handle"].stats["served"] = 45
    rep = collect("fast", app=app)
    assert (
        any(r.startswith("F9 kernel calls") for r in rep["refusals"])
        and rep["kernels"]["expected"]["ef2_trimul_fused"] == 96
    )
    c = counter_for("fast")
    c.calls["trimul_with_residual_frozen"] = 96
    ks = c.summary("bmm2", "refround_lean", [None, None])
    assert (
        ks["applied"]
        and ks["kernel_calls"]["trimul_with_residual_frozen"] == 96 == ks["expected"]["trimul_with_residual_frozen"]
        and ks["expected"]["ef2_trimul_fused"] == 0
    )
    assert collect("exact", log=LOG_BY_MODE["exact"])["kernels"]["applied"]  # `exact` mode expects no kernel calls.
    c = counter_for("exact")
    c.calls["transition_refround"] = 2
    assert any(
        r.startswith("F9 mode exact ran kernels that belong to mode fast")
        for r in collect("exact", log=LOG_BY_MODE["exact"], counter=c)["refusals"]
    )


def test_F9_t16_transition_forward_census(monkeypatch):
    lv = lambda rep: next(l for l in rep["levers"] if l["name"] == "ef2_t16_transition")
    rep = collect("exact", log=LOG_BY_MODE["exact"])
    assert (
        lv(rep) == {"name": "ef2_t16_transition", "state": "off", "served": None, "fallback": {}, "extra": {}}
        and rep["t16_transition"] is None
    )
    rep = collect("fast")
    served = lv(rep)["served"]
    assert (
        rep["applied"]
        and lv(rep)["state"] == "on"
        and served == 48
        and lv(rep)["extra"]["cubin"] == "2f600bd17b86"
        and lv(rep)["extra"]["canary"].startswith("pass:102:bitwise")
    )
    assert lv(collect("big", n_tokens=900))["state"] == "on"
    monkeypatch.setattr(
        sys.modules["ef2_t16_transition"], "describe", lambda: t16_describe("on", served=40, fallback={"shape": 8})
    )
    rep = collect("fast")
    assert any(r.startswith("F9 ef2_t16_transition is enabled, but ran 40 of 48") for r in rep["refusals"]) and lv(rep)[
        "fallback"
    ] == {"shape": 8}
    monkeypatch.setattr(
        sys.modules["ef2_t16_transition"],
        "describe",
        lambda: t16_describe("stepped_aside", reason="not_sm_90:sm_80", fallback={"not_live": 48}),
    )
    rep = collect("fast")
    assert (
        rep["applied"]
        and lv(rep)["state"] == "stepped_aside"
        and lv(rep)["extra"]["reason"] == "not_sm_90:sm_80"
        and lv(rep)["served"] == 0
    )
    assert any(
        e.startswith("ef2_t16_transition is off on this machine (not_sm_90:sm_80") for e in rep["events"]
    ) and not any("t16" in r for r in rep["refusals"])
    monkeypatch.setattr(sys.modules["ef2_t16_transition"], "describe", lambda: t16_describe("off"))
    assert any(r.startswith("F9 ef2_t16_transition") and "never enabled" in r for r in collect("fast")["refusals"])
    import types as _types

    rep = collect(
        "fast", BD=_types.SimpleNamespace(**dict(vars(BD), _LEVERS_OFF=("ef2_t16_transition",), _KIT_ASIDE={}))
    )
    assert (
        lv(rep)["state"] == "ablated" and not any("t16" in r for r in rep["refusals"]) and rep["t16_transition"] is None
    )
    monkeypatch.delitem(sys.modules, "ef2_t16_transition")
    monkeypatch.setattr("builtins.__import__", _refuse_import("ef2_t16_transition"))
    assert any(r.startswith("F9 ef2_t16_transition") and "not imported" in r for r in collect("fast")["refusals"])


def test_F9_kd3_gemmswiglu_forward_census(monkeypatch):
    from .. import report as R

    lv = lambda rep: next(l for l in rep["levers"] if l["name"] == "ef2_kd3_gemmswiglu")
    rep = collect("exact", log=LOG_BY_MODE["exact"])
    assert (
        lv(rep) == {"name": "ef2_kd3_gemmswiglu", "state": "off", "served": None, "fallback": {}, "extra": {}}
        and rep["kd3_gemmswiglu"] is None
    )
    rep = collect("fast")
    assert (
        rep["applied"]
        and rep["refusals"] == []
        and lv(rep)
        == {
            "name": "ef2_kd3_gemmswiglu",
            "state": "off",
            "served": None,
            "fallback": {},
            "extra": {"reason": "t16_serves"},
        }
    )
    assert (
        R.lever_line(lv(rep)) == "LEVER name=ef2_kd3_gemmswiglu state=off served=static fallback=none reason=t16_serves"
    )
    monkeypatch.setattr(
        sys.modules["ef2_t16_transition"],
        "describe",
        lambda: t16_describe("stepped_aside", reason="not_sm_90:sm_80", fallback={"not_live": 48}),
    )
    for mode in ("fast", "big"):
        rep = collect(mode)
        assert (
            rep["applied"]
            and rep["refusals"] == []
            and lv(rep)["state"] == "on"
            and lv(rep)["served"] == 48
            and lv(rep)["extra"] == {"kernel": "w12swiglu.1", "tile": "128x64x64g8w8s3", "cc": "sm_80"}
        )
        assert (
            R.lever_line(lv(rep))
            == "LEVER name=ef2_kd3_gemmswiglu state=on served=48 fallback=none kernel=w12swiglu.1 "
            "tile=128x64x64g8w8s3 cc=sm_80"
        )
    monkeypatch.setattr(
        sys.modules["ef2_kd3_gemmswiglu"], "describe", lambda: gsw_describe("on", served=40, fallback={"h": 8})
    )
    rep = collect("fast")
    assert any(r.startswith("F9 ef2_kd3_gemmswiglu is enabled, but ran 40 of 48") for r in rep["refusals"]) and lv(rep)[
        "fallback"
    ] == {"h": 8}
    monkeypatch.setattr(
        sys.modules["ef2_kd3_gemmswiglu"], "describe", lambda: gsw_describe("stepped_aside", reason="cc_untuned:sm_89")
    )
    rep = collect("big")
    assert (
        rep["applied"]
        and rep["refusals"] == []
        and lv(rep)["state"] == "stepped_aside"
        and lv(rep)["extra"] == {"reason": "cc_untuned:sm_89", "cc": "sm_89"}
    )
    assert any(e.startswith("ef2_kd3_gemmswiglu is off on this machine (cc_untuned:sm_89") for e in rep["events"])
    assert (
        R.lever_line(lv(rep))
        == "LEVER name=ef2_kd3_gemmswiglu state=stepped_aside served=0 fallback=none reason=cc_untuned:sm_89 cc=sm_89"
    )
    monkeypatch.setattr(sys.modules["ef2_kd3_gemmswiglu"], "describe", lambda: gsw_describe("off"))
    assert any(r.startswith("F9 ef2_kd3_gemmswiglu") and "never enabled" in r for r in collect("fast")["refusals"])
    monkeypatch.setattr(sys.modules["ef2_kd3_gemmswiglu"], "describe", lambda: gsw_describe("on", served=48))
    rep = collect(
        "fast", BD=types.SimpleNamespace(**dict(vars(BD), _LEVERS_OFF=("ef2_kd3_gemmswiglu",), _KIT_ASIDE={}))
    )
    assert (
        lv(rep)["state"] == "ablated"
        and not any("gemmswiglu" in r for r in rep["refusals"])
        and rep["kd3_gemmswiglu"] is None
    )
    monkeypatch.delitem(sys.modules, "ef2_kd3_gemmswiglu")
    monkeypatch.setattr("builtins.__import__", _refuse_import("ef2_kd3_gemmswiglu"))
    assert any(r.startswith("F9 ef2_kd3_gemmswiglu") and "not imported" in r for r in collect("fast")["refusals"])


def _refuse_import(name):
    import builtins

    real = builtins.__import__

    def imp(n, *a, **k):
        if n == name:
            raise ImportError(n)
        return real(n, *a, **k)

    return imp


def test_F10_guard_recorded_or_refused():
    rep = collect("fast")
    assert rep["state_guard"] == {"diffs": 0}
    rep = collect("fast", BD=types.SimpleNamespace(_STATE_GUARD=None))
    assert any(r.startswith("F10 no state guard") for r in rep["refusals"])


def test_missing_activation_line_refused():
    rep = collect("fast", log="nothing here")
    assert any(r.startswith("missing: the log has no") for r in rep["refusals"])


def test_exact_arm_with_kernels_refused_and_fast_without_refused():
    app = app_for("exact")
    for m in app.inversion_models.values():
        m._agk_cfg = Cfg("bmm2", "refround_lean")
    rep = collect("exact", app=app, log=LOG_BY_MODE["exact"], counter=counter_for("exact"))
    assert any("mode exact expects the trunk config trimul=None transition=None," in r for r in rep["refusals"])
    app = app_for("exact")
    for m in app.inversion_models.values():
        m.__dict__["_ef2_trimul_handle"] = types.SimpleNamespace(variant="fused", stats={"served": 0, "fallback": 0})
    assert any(
        "trimul is turned off in mode exact, but ef2_trimul variant 'fused' is enabled" in r
        for r in collect("exact", app=app, log=LOG_BY_MODE["exact"], counter=counter_for("exact"))["refusals"]
    )
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._agk_cfg = Cfg("bmm2", "refround_lean")
    rep = collect("fast", app=app)
    assert any("mode fast expects the trunk config trimul=None transition=refround_lean," in r for r in rep["refusals"])
    app = app_for("fast")
    for m in app.inversion_models.values():
        m.__dict__.pop("_ef2_trimul_handle")
    assert any(
        r.startswith("F9 ESMFold2-Experimental-Fast: mode fast ran without the fused triangle multiplication")
        for r in collect("fast", app=app)["refusals"]
    )


def test_F5_memory_plan_missing_or_forced_refused():
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._bwd_ckpt = None
    assert any(
        r.startswith("F5 ESMFold2-Experimental-Fast: the memory plan (ef2_bwd_ckpt) is not enabled")
        for r in collect("fast", app=app)["refusals"]
    )
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._bwd_ckpt["forced"] = True
    rep = collect("fast", app=app)
    assert any("the checkpoint policy was forced" in r for r in rep["refusals"]) and any(
        f.startswith("F5 ") for f in rep["fallback"]
    )


def test_F11_loop_and_sampler_levers_that_switch_themselves_off_refused(monkeypatch):
    rep = collect("fast")
    names = [l["name"] for l in rep["levers"]]
    assert (
        len(names) == 23
        and names[:4] == ["ef2_bwd_ckpt", "trimul", "ef2_trimul_nosave", "chunk"]
        and names[names.index("ef2_esmc_graph") + 1] == "ef2_esmc_hoist"
        and all(l["state"] == "on" for l in rep["levers"] if l["name"] != "ef2_kd3_gemmswiglu")
    ), rep["levers"]
    # The fused SwiGLU kernel stays off while the t16 transition kernel runs.
    assert names[names.index("ef2_t16_transition") + 1] == "ef2_kd3_gemmswiglu" and rep["levers"][
        names.index("ef2_kd3_gemmswiglu")
    ] == {
        "name": "ef2_kd3_gemmswiglu",
        "state": "off",
        "served": None,
        "fallback": {},
        "extra": {"reason": "t16_serves"},
    }
    assert len(collect("exact")["levers"]) == 21
    from .. import report as R

    prep_bad = types.ModuleType("ef2_loop_prep")
    prep_bad.stats = lambda BD: {
        "served": 150,
        "mismatch": 2,
        "fallback_anchor": 2,
        "fallback_signature": 0,
        "splice_off": 1,
        "pin_failed": "cudaErrorNotSupported",
        "fallback_pageable": 12,
    }
    # `ef2_loop_prep` disabling its feature pass or splice, or failing to pin memory, is recorded
    # without failing the run.
    monkeypatch.setitem(sys.modules, "ef2_loop_prep", prep_bad)
    rep = collect("fast")
    assert not any("ef2_loop_prep" in r for r in rep["refusals"]) and aside_reasons(rep, "ef2_loop_prep") == [
        "mismatch:2,anchor:2",
        "splice_off:1",
        "pin_failed",
    ], (rep["refusals"], rep["asides"])
    assert (
        R.lever_line(lever(rep, "ef2_loop_prep")).endswith(
            " mismatch=2 splice_off=1 aside=mismatch:2,anchor:2,splice_off:1,pin_failed"
        )
        and lever(rep, "ef2_loop_prep")["state"] == "on"
    )
    assert "fallback=ef2_loop_prep " in R.evidence_line(rep, "fast") and rep["applied"]
    prep_none = types.ModuleType("ef2_loop_prep")
    prep_none.stats = lambda BD: {
        "served": 0,
        "mismatch": 1,
        "fallback_anchor": 0,
        "fallback_signature": 1,
        "splice_off": 0,
    }
    monkeypatch.setitem(sys.modules, "ef2_loop_prep", prep_none)
    assert R.lever_line(lever(collect("fast"), "ef2_loop_prep")).startswith(
        "LEVER name=ef2_loop_prep state=stepped_aside served=0 "
    ) and R.lever_line(lever(collect("fast"), "ef2_loop_prep")).endswith(" reason=mismatch:1,signature:1")
    monkeypatch.setitem(sys.modules, "ef2_loop_prep", types.ModuleType("ef2_loop_prep"))
    sys.modules["ef2_loop_prep"].stats = FAKE_LEVERS["ef2_loop_prep"]["stats"]
    bd = types.SimpleNamespace(
        _STATE_GUARD=Guard(),
        _ef2_loop_pppl=None,
        _ef2_esmc_overlap=types.SimpleNamespace(
            stats={"served": 0, "computed": 150, "fallback": {"early_failed:RuntimeError": 3}}
        ),
        _FEATURE_CACHE={},
    )
    rep = collect("fast", BD=bd)
    words = " | ".join(rep["refusals"])
    assert "F11 ef2_loop_pppl is not enabled" in words and "ef2_esmc_overlap" not in words
    assert (
        aside_reasons(rep, "ef2_esmc_overlap") == ["early_failed:RuntimeError:3"]
        and R.lever_line(lever(rep, "ef2_esmc_overlap"))
        == "LEVER name=ef2_esmc_overlap state=stepped_aside served=0 fallback=early_failed:RuntimeError:3 "
        "computed=150 reason=early_failed:RuntimeError:3"
    )
    app = app_for("fast")
    for m in app.inversion_models.values():
        m._sg_state.stats["capture_failed"] = 1
        m._sg_state.last_failure = "OutOfMemoryError at capture"
    # A sampler-graph capture that fails after its retry falls back to eager sampling and is recorded, not rejected.
    rep = collect("fast", app=app)
    assert (
        rep["refusals"] == []
        and aside_reasons(rep, "ef2_sampler_graph") == ["capture_failed:1", "capture_failed:1"]
        and R.lever_line(lever(rep, "ef2_sampler_graph"))
        == "LEVER name=ef2_sampler_graph state=on served=95 fallback=capture_failed:1 captures=5 "
        "samples=5 aside=capture_failed:1"
    )
    assert "last_failure=OutOfMemoryError at capture" in rep["fallback"][0]
    hoist_bad = types.ModuleType("ef2_esmc_hoist")
    hoist_bad.stats = lambda m: {
        "served": 1,
        "full": 2,
        "anchored": 0,
        "fallback": {"anchor": 147, "form": 3},
        "off": "anchor",
        "live": "82/199",
    }
    monkeypatch.setitem(sys.modules, "ef2_esmc_hoist", hoist_bad)
    rep = collect("exact")
    assert (
        not any("ef2_esmc_hoist" in r for r in rep["refusals"])
        and aside_reasons(rep, "ef2_esmc_hoist") == ["off:anchor"]
        and R.lever_line(lever(rep, "ef2_esmc_hoist"))
        == "LEVER name=ef2_esmc_hoist state=on served=1 fallback=anchor:147,form:3 aside=off:anchor "
        "full=2 anchored=0 live=82/199"
    ), rep["levers"]
    hoist_inert = types.ModuleType("ef2_esmc_hoist")
    hoist_inert.stats = lambda m: {"served": 0, "full": 150, "anchored": 0, "fallback": {}, "off": None}
    monkeypatch.setitem(sys.modules, "ef2_esmc_hoist", hoist_inert)
    rep = collect("exact")
    assert (
        not any("ef2_esmc_hoist" in r for r in rep["refusals"])
        and R.lever_line(lever(rep, "ef2_esmc_hoist"))
        == "LEVER name=ef2_esmc_hoist state=stepped_aside served=0 fallback=none "
        "reason=never_served full=150 anchored=0"
    ), rep["levers"]
    monkeypatch.delitem(sys.modules, "ef2_esmc_hoist")
    assert "F11 ef2_esmc_hoist is not enabled" in collect("exact")["refusals"]
    hoist_aside = types.ModuleType("ef2_esmc_hoist")
    hoist_aside.PROVEN_CC = {(9, 0): "sm_90"}
    hoist_aside.stats = lambda m: {
        "served": 0,
        "full": 0,
        "anchored": 0,
        "captures": 0,
        "fallback": {},
        "off": None,
        "live": None,
        "cc": "sm_80",
        "stepped_aside": "cc_unproven:sm_80",
        "installed": False,
    }
    monkeypatch.setitem(sys.modules, "ef2_esmc_hoist", hoist_aside)
    rep = collect("exact")
    lv = next(l for l in rep["levers"] if l["name"] == "ef2_esmc_hoist")
    assert (
        not any("ef2_esmc_hoist" in r for r in rep["refusals"])
        and lv["state"] == "stepped_aside"
        and lv["served"] == 0
        and lv["extra"]["reason"] == "cc_unproven:sm_80"
        and lv["extra"]["cc"] == "sm_80"
    ), (lv, rep["refusals"])
    assert any(
        e.startswith("F11 ef2_esmc_hoist is off (cc_unproven:sm_80") and "only verified on sm_90" in e
        for e in rep["events"]
    ), rep["events"]
    from ef2inv_opt import report as R

    assert (
        R.lever_line(lv)
        == "LEVER name=ef2_esmc_hoist state=stepped_aside served=0 fallback=none reason=cc_unproven:sm_80 cc=sm_80"
    )


def test_stock_arm_kit_lines():
    assert EV.stock_lever_lines("2026 INFO fast kit: exact, checkpoint policy ckpt:12 for 195 tokens\nplain line") == [
        "2026 INFO fast kit: exact, checkpoint policy ckpt:12 for 195 tokens"
    ]
    assert EV.stock_lever_lines("Step 5 loss 1.0\n") == []
    assert EV.fastkit_lines(LOG) == [{"mode": "agk3", "ckpt": "ckpt:12", "tokens": "195"}] and EV.fastkit_lines(
        LOG_BY_MODE["big"]
    ) == [{"mode": "big", "ckpt": "block", "tokens": "195"}]


def test_envproof_off_arm(tmp_path):
    rec = envproof.prove(
        PREFIXES,
        None,
        arm="off",
        environ={"HF_HOME": "/x", "PATH": "/bin"},
        modules=dict(STANDIN, os=None),
        path=["/usr/lib"],
    )
    assert rec["clean"] and rec["modal"] == P.SDK_STANDIN and rec["stub_dirs_on_path"] == [], rec
    rec = envproof.prove(PREFIXES, None, arm="off", environ={"EF2_FAST_KIT": "off"}, modules=dict(STANDIN), path=[])
    assert not rec["clean"] and rec["forbidden_present"] == ["EF2_FAST_KIT"]
    rec = envproof.prove(
        PREFIXES, None, arm="off", environ={}, modules=dict(STANDIN, ef2_autograd_kernels=None), path=[]
    )
    assert "kit modules were imported too early: ['ef2_autograd_kernels']" in rec["problems"]
    rec = envproof.prove(PREFIXES, None, arm="off", environ={}, modules=dict(STANDIN), path=[P.KDIR])
    assert any(p.startswith("the kit directory must") for p in rec["problems"])
    rec = envproof.prove(PREFIXES, None, arm="off", environ={}, modules=dict(STANDIN, torch=None), path=[])
    assert any(p.startswith("the original's modules were imported too early") for p in rec["problems"])
    assert envproof.line(rec).startswith("ENV-CLEAN FAIL: ") and "arm=stock" in envproof.line(rec)
    rec = envproof.prove(PREFIXES, None, arm="off", environ={}, modules={}, path=[])
    assert "the kit's stub for modal is not loaded" in rec["problems"]
    foreign = type(sys)("modal")
    foreign.__file__ = "/site-packages/modal/__init__.py"
    rec = envproof.prove(PREFIXES, None, arm="off", environ={}, modules={"modal": foreign}, path=[])
    assert any(
        p.startswith("modal was imported from '/site-packages/modal/__init__.py' instead of the kit's stub")
        for p in rec["problems"]
    )
    stubs = tmp_path / "stubs"
    (stubs / "modal").mkdir(parents=True)
    (stubs / "modal" / "__init__.py").write_text("")
    rec = envproof.prove(PREFIXES, None, arm="off", environ={}, modules=dict(STANDIN), path=[str(stubs)])
    assert f"a directory of modal stubs must not be on sys.path: ['{stubs}']" in rec["problems"]


def test_every_prefix_the_kit_reads_is_forbidden():
    reads = P.PINS["stock_environment"]["kit_reads"]
    for var in reads:
        assert any((var.startswith(p) if p.endswith("_") else var == p) for p in PREFIXES), var


def _user_backend_app(mode, backend):
    app = app_for(mode)
    for m in app.hf_critic_models.values():
        m.set_kernel_backend(backend)
    return app


def test_a_user_kernel_backend_on_big_keeps_the_fused_kernel():
    from .. import report as R

    for kb, word in ((None, "None"), ("fused", "fused")):
        bd = types.SimpleNamespace(
            **dict(
                vars(bd_for("big")),
                _USER_SWITCHES={"kernel_backend": kb},
            )
        )
        rep = collect(
            "big",
            BD=bd,
            app=_user_backend_app("big", kb),
            critic_switches=modes.MODES["big"].critic_switches("shipped", kb),
        )
        assert (
            rep["refusals"] == []
            and rep["applied"]
            and rep["user_switches"] == {"kernel_backend": word}
            and rep["fallback"] == []
        ), (kb, rep["refusals"])
        assert R.lever_line(
            lever(rep, "trimul")
        ) == "LEVER name=trimul state=on served=48 fallback=stock_path:4 kernel=fused"
    rep = collect(
        "big",
        BD=types.SimpleNamespace(**dict(vars(bd_for("big")), _USER_SWITCHES={"kernel_backend": "cuequivariance"})),
        critic_switches=modes.MODES["big"].critic_switches("shipped", "cuequivariance"),
    )
    assert rep["refusals"] == []


def test_exact_accepts_the_users_pair_stack_switches():
    from .. import report as R

    for kb in (None, "fused"):
        bd = types.SimpleNamespace(
            **dict(
                vars(BD),
                _USER_SWITCHES={"kernel_backend": kb},
            )
        )
        rep = collect(
            "exact",
            BD=bd,
            app=_user_backend_app("exact", kb),
            counter=counter_for("exact"),
            critic_switches=modes.MODES["exact"].critic_switches(None, kb),
        )
        assert rep["refusals"] == [] and rep["applied"] and rep["fallback"] == [], (kb, rep["refusals"])
        assert (
            R.lever_line(lever(rep, "trimul"))
            == "LEVER name=trimul state=off served=static fallback=none kernel=stock"
        )
        states = {l["name"]: l["state"] for l in rep["levers"]}
        assert (
            states["ef2_bwd_ckpt"]
            == states["ef2_loop_prep"]
            == states["ef2_esmc_graph"]
            == states["ef2_pppl_graph"]
            == "on"
            and "chunk" not in states
        )
    app = app_for("exact")  # Simulate `--chunk-size 64` applied to every model.
    for m in app.inversion_models.values():
        for blk in m.folding_trunk.blocks:
            blk.tri_mul_out._chunk_size = blk.tri_mul_in._chunk_size = blk.pair_transition._chunk_size = 64
    for m in app.hf_critic_models.values():
        m.set_chunk_size(64)
    bd = types.SimpleNamespace(**dict(vars(BD), _USER_SWITCHES={"chunk_size": 64}))
    rep = collect(
        "exact",
        BD=bd,
        app=app,
        counter=counter_for("exact"),
        critic_switches=modes.MODES["exact"].critic_switches(64, "cuequivariance"),
    )
    assert (
        rep["refusals"] == []
        and rep["applied"]
        and rep["fallback"] == []
        and rep["user_switches"] == {"chunk_size": "64"}
    ), rep["refusals"]
    assert (
        R.lever_line(lever(rep, "chunk")) == "LEVER name=chunk state=user served=static fallback=none size=64 models=2"
    )
    assert (
        R.lever_line(lever(rep, "ef2_bwd_ckpt"))
        == "LEVER name=ef2_bwd_ckpt state=on served=static fallback=none policy=ckpt:12 kept_per_pass=12/24 "
        "kernels=stock copies=2 plan_row=stock(unchunked-priced)"
    )
    assert any(
        r.endswith(
            "instead of the user's --chunk-size 64 ({'trunk.tri_mul_out': None, 'trunk.tri_mul_in': None, "
            "'trunk.pair_transition': None})"
        )
        or "instead of the user's --chunk-size 64" in r
        for r in collect("exact", BD=bd, app=app_for("exact"), counter=counter_for("exact"))["refusals"]
    )
    rep = collect("exact", counter=counter_for("exact"))
    assert (
        rep["refusals"] == []
        and "chunk" not in {l["name"] for l in rep["levers"]}
        and "plan_row" not in lever(rep, "ef2_bwd_ckpt")["extra"]
        and rep["user_switches"] == {}
    )


def test_a_user_chunk_on_big_is_recorded_as_the_users_and_only_an_unexplained_chunk_is_refused():
    from .. import report as R

    app = app_for("big")
    for m in app.inversion_models.values():
        for blk in m.folding_trunk.blocks:
            blk.tri_mul_out._chunk_size = blk.tri_mul_in._chunk_size = blk.pair_transition._chunk_size = None
    bd = types.SimpleNamespace(
        **dict(vars(bd_for("big")), _KIT_ASIDE={"chunk": "user_chunk_size:none"}, _USER_SWITCHES={"chunk_size": None})
    )
    rep = collect("big", BD=bd, app=app, critic_switches=modes.MODES["big"].critic_switches(None, "shipped"))
    assert (
        rep["refusals"] == []
        and rep["applied"]
        and rep["fallback"] == []
        and R.lever_line(lever(rep, "chunk"))
        == "LEVER name=chunk state=user served=static fallback=none size=none models=2 yielded=64"
    ), (rep["refusals"], lever(rep, "chunk"))
    assert any(
        e.startswith("chunk: every model uses --chunk-size none instead of this mode's 64 (user_chunk_size:none)")
        for e in rep["events"]
    ) and "chunk=None" in R.evidence_line(rep, "big")
    rep = collect("big", app=app)
    assert any(
        "but no chunking was expected" not in r and "ran with chunk size None instead of the mode's 64" in r
        for r in rep["refusals"]
    ), rep["refusals"]
    app128 = app_for("fast")
    for m in app128.inversion_models.values():
        for blk in m.folding_trunk.blocks:
            blk.tri_mul_out._chunk_size = blk.tri_mul_in._chunk_size = blk.pair_transition._chunk_size = 128
    for m in app128.hf_critic_models.values():
        m.set_chunk_size(128)
    rep = collect(
        "fast",
        BD=types.SimpleNamespace(**dict(vars(BD), _USER_SWITCHES={"chunk_size": 128})),
        app=app128,
        critic_switches=modes.MODES["big"].critic_switches(128, "shipped"),
    )
    assert (
        rep["refusals"] == []
        and R.lever_line(lever(rep, "chunk"))
        == "LEVER name=chunk state=user served=static fallback=none size=128 models=2 yielded=64"
    )
    assert any(
        "ran with chunk size 64 instead of the user's --chunk-size 128" in r
        for r in collect("fast", BD=types.SimpleNamespace(**dict(vars(BD), _USER_SWITCHES={"chunk_size": 128})))[
            "refusals"
        ]
    )


def test_the_ablation_word_reads_state_ablated_never_a_refusal_and_a_lever_that_failed_still_refuses(monkeypatch):
    from .. import report as R

    off = ("ef2_loop_prep", "ef2_loop_pppl", "ef2_esmc_overlap", "chunk", "ef2_esmc_hoist")
    bd = types.SimpleNamespace(
        _STATE_GUARD=Guard(),
        _ef2_loop_pppl=None,
        _ef2_esmc_overlap=None,
        _FEATURE_CACHE={},
        _LEVERS_OFF=off,
        _KIT_ASIDE={},
    )
    monkeypatch.setitem(sys.modules, "ef2_loop_prep", types.ModuleType("ef2_loop_prep"))
    sys.modules["ef2_loop_prep"].stats = lambda BD: {}
    monkeypatch.delitem(sys.modules, "ef2_esmc_hoist")
    app = app_for("fast")
    for m in app.inversion_models.values():
        for blk in m.folding_trunk.blocks:
            blk.tri_mul_out._chunk_size = blk.tri_mul_in._chunk_size = blk.pair_transition._chunk_size = None
    rep = collect("fast", BD=bd, app=app)
    assert rep["refusals"] == [] and rep["applied"] and rep["ablated"] == list(off), rep["refusals"]
    states = {l["name"]: l["state"] for l in rep["levers"]}
    assert (
        all(states[n] == "ablated" for n in off)
        and all(v == "on" for n, v in states.items() if n not in off and n != "ef2_kd3_gemmswiglu")
        and states["ef2_kd3_gemmswiglu"] == "off"
    ), states
    ev = R.evidence_line(rep, "fast")
    assert (
        ev.endswith(" ablated=" + ",".join(off))
        and "levers=applied" in ev
        and "chunk=None" in ev
        and R.lever_line(rep["levers"][3]) == "LEVER name=chunk state=ablated served=static fallback=none models=2"
    )
    rep = collect("fast", BD=types.SimpleNamespace(**dict(vars(bd), _LEVERS_OFF=("chunk",))), app=app)
    words = " | ".join(rep["refusals"])
    assert (
        "F11 ef2_loop_prep is not enabled" in words
        and "F11 ef2_loop_pppl is not enabled" in words
        and "F11 ef2_esmc_hoist is not enabled" in words
        and not rep["applied"]
    ), words
    rep = collect(
        "fast", BD=types.SimpleNamespace(**dict(vars(BD), _LEVERS_OFF=("ef2_lazy_structure",), _KIT_ASIDE={}))
    )
    assert any(
        r.startswith("ef2_lazy_structure: turned off by MODEL_OPT_LEVERS_OFF, but was on after the design")
        for r in rep["refusals"]
    ), rep["refusals"]
    assert "ablated=" not in R.evidence_line(collect("fast"), "fast") and "ablated=" not in R.active_line(
        modes.MODES["fast"], {"ablated": []}
    )
    assert " ablated=chunk line=" in R.active_line(modes.MODES["fast"], {"ablated": ["chunk"]})


def test_the_trunk_pool_size_rule_words():
    """Check which modes and token counts get a trunk graph pool."""
    from .. import fastkit as FK

    assert (
        FK.trunk_pool_wanted("agk3", 195) is True
        and FK.trunk_pool_wanted("agk3", 256) is True
        and FK.trunk_pool_wanted("agk3", 257) is False
        and FK.trunk_pool_wanted("exact", 195) is True
    )
    assert (
        FK.pool_word("agk3", 195) == "2 slots"
        and FK.pool_word("agk3", 300) == "none above 256 tokens"
        and FK.pool_word("agk3", 195, True) == "none (ablated)"
    )
    # `big` mode has no pool at any size.
    assert (
        FK.trunk_pool_wanted("big", 195) is False
        and FK.trunk_pool_wanted("big", 257) is False
        and FK.pool_word("big", 195) == FK.pool_word("big", 300) == FK.pool_word("big", 195, True) == "none"
    )
