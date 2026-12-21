"""Check that a mode's optimizations ran, and record any that fell back."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

KIT_LINE_PATTERNS = (
    r"\[ef2_",
    r"EF2_FAST_KIT",
    r"fast kit:",
    r"\bagk\b",
    r"pppl_graph",
    r"ef2_esmc_graph",
    r"checkpoint policy",
)
FASTKIT_LINE_RE = re.compile(r"fast kit: (?P<mode>\w+), checkpoint policy (?P<ckpt>[\w:]+) for (?P<tokens>\d+) tokens")
PINNED_EXP_PREFIX = "libdevice"


def stock_lever_lines(log_text: str) -> List[str]:
    """Return log lines that contain a kit marker. An `off` run should have none."""
    pats = [re.compile(p) for p in KIT_LINE_PATTERNS]
    return [ln for ln in log_text.splitlines() if any(p.search(ln) for p in pats)]


def fastkit_lines(log_text: str) -> List[dict]:
    """Parse the kit's activation lines into mode, checkpoint policy and token count."""
    return [m.groupdict() for m in FASTKIT_LINE_RE.finditer(log_text)]


class LogCapture(logging.Handler):
    """Capture log records as formatted text."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines: List[str] = []
        self.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))

    def emit(self, record):
        try:
            self.lines.append(self.format(record))
        except Exception:
            pass

    def text(self) -> str:
        return "\n".join(self.lines)


def probe_before(mode_name: str, agk=None, torch=None) -> Dict[str, Any]:
    """Probe conditions that the mode's optimizations depend on.

    Return a dict of results with `refusals` and `events` lists.
    """
    from . import fastkit as FK
    from .modes import MODES

    facts: Dict[str, Any] = {"refusals": [], "events": []}
    m = MODES.get(mode_name)
    # None for `off`, which installs nothing.
    comp = FK.COMPOSITION.get(m.kit_switch) if (m is not None and m.kit_switch) else None
    if torch is not None:
        facts["cuda_graph_register_generator_state"] = hasattr(
            getattr(torch.cuda, "CUDAGraph", object), "register_generator_state"
        )
        dev = "cuda" if getattr(getattr(torch, "cuda", None), "is_available", lambda: False)() else None
        facts["bmm_out_dtype_probe"] = dev or "none"
        if dev:  # Probe `out_dtype` only on CUDA.
            try:
                a = torch.zeros(1, 2, 2, dtype=torch.bfloat16, device=dev)
                b = torch.zeros(1, 2, 2, dtype=torch.bfloat16, device=dev)
                torch.bmm(a, b, out_dtype=torch.float32)
                facts["bmm_out_dtype_supported"] = True
            except TypeError as e:
                facts["bmm_out_dtype_supported"] = False
                facts["bmm_out_dtype_error"] = str(e)[:200]
            except RuntimeError as e:
                facts["bmm_out_dtype_supported"] = "TypeError" not in type(e).__name__
                facts["bmm_out_dtype_error"] = str(e)[:200]
        else:
            facts["bmm_out_dtype_supported"] = None
    if agk is not None:
        facts["agk_KERNELS_OK"] = bool(getattr(agk, "KERNELS_OK", False))
        facts["agk_KD3_OK"] = bool(getattr(agk, "_KD3_OK", False))
        facts["agk_EXP"] = str(getattr(agk, "_EXP", ""))
        if comp is not None and comp["transition"]:  # This mode requires the custom transition kernels.
            if not facts["agk_KERNELS_OK"]:
                facts["refusals"].append(
                    "F3/F4 the transformers fork's Triton kernels are unavailable "
                    f"({getattr(agk, '_IMPORT_ERR', None)!r})"
                )
            if not facts["agk_KD3_OK"]:
                facts["refusals"].append(f"F4 transition kernels unavailable (_EXP={facts['agk_EXP']!r})")
            if not facts["agk_EXP"].startswith(PINNED_EXP_PREFIX):
                facts["events"].append(
                    f"F4 the kernels use this Triton version's exp, {facts['agk_EXP']!r} (the pinned version "
                    f"uses {PINNED_EXP_PREFIX!r})"
                )
            if facts.get("bmm_out_dtype_supported") is False:
                facts["events"].append(
                    "F3 this PyTorch version doesn't support torch.bmm(out_dtype=), which this mode doesn't need"
                )
    if (
        comp is not None
        and comp["pool"]
        and torch is not None
        and not facts.get("cuda_graph_register_generator_state", True)
    ):
        facts["refusals"].append(
            "F8 this PyTorch version has no torch.cuda.CUDAGraph.register_generator_state, which the trunk's CUDA "
            "graphs need. Install the pinned version"
        )
    return facts


class KernelCounter:
    """Count calls to the kit's kernel entry points and to the pair-update blocks.

    The entry points are wrapped with pass-throughs, so numerics are unchanged.
    """

    def __init__(self):
        self.calls = {"trimul_with_residual_frozen": 0, "transition_refround": 0}
        self.block_calls = {"grad_bf16": 0, "other": 0}
        self._handles = []

    def install(self, agk, models: List[Any], torch) -> None:
        for name in list(self.calls):
            orig = getattr(agk, name, None)
            if orig is None:
                continue

            def make(nm, fn):
                def wrapped(*a, **k):
                    self.calls[nm] += 1
                    return fn(*a, **k)

                wrapped.__wrapped__ = fn
                return wrapped

            setattr(agk, name, make(name, orig))
        try:
            from transformers.models.esmfold2 import modeling_esmfold2_common as C
        except Exception:
            return

        def pre(m, args, kwargs=None):
            pair = args[0] if args else (kwargs or {}).get("pair")
            ok = (
                pair is not None
                and torch.is_grad_enabled()
                and getattr(pair, "dtype", None) == torch.bfloat16
                and getattr(pair, "is_cuda", False)
            )
            self.block_calls["grad_bf16" if ok else "other"] += 1

        for model in models:
            for m in model.modules():
                if isinstance(m, C.PairUpdateBlock):
                    self._handles.append(m.register_forward_pre_hook(pre))

    def summary(
        self, cfg_trimul: Optional[str], cfg_transition: Optional[str], trimul_handles=(), nosave_handles=()
    ) -> Dict[str, Any]:
        """Compare kernel call counts with those expected from grad-mode bf16 block calls.

        Each block call runs two triangle multiplications. The expected fused count excludes those
        handled by `ef2_trimul_nosave`.
        """
        handles = {id(h): h for h in (trimul_handles or ()) if h is not None and getattr(h, "variant", None) == "fused"}
        fused = bool(handles)
        nosave = sum(
            int(h.stats.get("served", 0))
            for h in {id(h): h for h in (nosave_handles or ()) if h is not None and getattr(h, "on", False)}.values()
        )
        calls = dict(
            self.calls,
            ef2_trimul_fused=sum(int(h.stats.get("served", 0)) for h in handles.values()),
            ef2_trimul_nosave=nosave,
        )
        exp = {
            "trimul_with_residual_frozen": 2 * self.block_calls["grad_bf16"] if cfg_trimul else 0,
            "transition_refround": self.block_calls["grad_bf16"] if cfg_transition else 0,
            "ef2_trimul_fused": (2 * self.block_calls["grad_bf16"] - nosave) if fused else 0,
        }
        wanted = {k: v for k, v in exp.items() if v > 0}
        stock = cfg_trimul is None and cfg_transition is None and not fused
        return {
            "kernel_calls": calls,
            "block_calls": dict(self.block_calls),
            "expected": exp,
            "applied": stock or (bool(wanted) and all(calls[k] == v for k, v in wanted.items())),
        }


# Submodules that PairUpdateBlock.set_chunk_size passes the chunk size to.
CHUNKED_SUBMODULES = ("tri_mul_out", "tri_mul_in", "pair_transition")


def chunk_attrs(model) -> Dict[str, Any]:
    """Return the fold model's chunk-size attributes by dotted name, or {} if none.

    Of the trunk blocks, only block 0 is read, as set_chunk_size gives every block the same value.
    """
    found: Dict[str, Any] = {}
    trunk = getattr(model, "folding_trunk", None)
    blocks = getattr(trunk, "blocks", None)
    block0 = blocks[0] if blocks is not None and len(blocks) else None

    def scan(prefix, obj):
        if obj is None:
            return
        names = set(getattr(obj, "__dict__", {})) | {
            n for n in dir(type(obj)) if isinstance(getattr(type(obj), n, None), property)
        }
        for n in sorted(names):
            if "chunk" in n.lower() and not n.startswith("__"):
                try:
                    v = getattr(obj, n)
                except Exception:  # noqa: BLE001
                    v = "<unreadable>"
                if v is None or (isinstance(v, (int, str, bool)) and not callable(v)):
                    found[f"{prefix}.{n}"] = v

    for prefix, obj in (
        ("model", model),
        ("folding_trunk", trunk),
        ("folding_trunk.config", getattr(trunk, "config", None)),
        ("folding_trunk.cfg", getattr(trunk, "cfg", None)),
        ("folding_trunk.blocks[0]", block0),
    ):
        scan(prefix, obj)
    for sub in CHUNKED_SUBMODULES:
        m = getattr(block0, sub, None) if block0 is not None else None
        scan(f"folding_trunk.blocks[0].{sub}", m)
        scan(f"folding_trunk.blocks[0].{sub}._engine", getattr(m, "_engine", None))
    return found


def chunk_value(chunks: Dict[str, Any]):
    """Return the chunk size from a `chunk_attrs` result, or None if unchunked or unknown."""
    judged = {k: v for k, v in chunks.items() if any(f".{sub}." in k + "." for sub in CHUNKED_SUBMODULES)} or chunks
    if not judged or any(v is None for v in judged.values()):
        return None
    ints = [v for v in judged.values() if isinstance(v, int) and not isinstance(v, bool)]
    return ints[0] if ints else None


def _fb_words(d: Optional[dict], keys=None) -> Dict[str, int]:
    """Return the nonzero fallback counters from an optimization's stats."""
    if not d:
        return {}
    out = {}
    fb = d.get("fallback")
    if isinstance(fb, dict):
        out.update({str(k): int(v) for k, v in fb.items() if v})
    elif isinstance(fb, int) and fb:
        out["stock_path"] = fb
    for k, v in d.items():
        if k.startswith("fallback_") and isinstance(v, int) and v and (keys is None or k in keys):
            out[k[len("fallback_") :]] = int(v)
    return out


ESMC_GRAPH_WARMUPS = 2  # Matches n_warmup in ef2_esmc_graph._GraphedESMC.


def lever_record(
    name: str, state: str, served=None, fallback: Optional[Dict[str, int]] = None, **extra
) -> Dict[str, Any]:
    """Build one optimization's status record.

    `served` is the number of calls it handled, or None if it has no per-call counter.
    """
    return {
        "name": name,
        "state": state,
        "served": served,
        "fallback": dict(fallback or {}),
        "extra": {k: v for k, v in extra.items() if v is not None},
    }


def critic_census(app, expected: Optional[Dict[str, Any]], rep: Dict[str, Any], mode_name: str) -> Dict[str, Any]:
    """Read back the critic models' chunk size and kernel backend after the loop."""
    from . import stock_design as SD  # Imported here because stock_design imports this module.
    from .modes import CRITIC_MODELS_ATTR, MODES

    mode = MODES[mode_name]
    exp = dict(expected if expected is not None else mode.critic_switches(mode.chunk_size, mode.kernel_backend))
    scope = exp.get("scope") if isinstance(exp.get("scope"), dict) else {}
    want_chunk = exp.get("chunk_size", "shipped")
    want_backend = exp.get("kernel_backend", "shipped")
    state = "on" if (want_chunk != "shipped" or want_backend != "shipped") else "off"
    critics = SD.model_handles(app, attrs=(CRITIC_MODELS_ATTR,)) if app is not None else []
    readback = 0
    bad: List[str] = []
    if state == "on":
        for label, m in critics:
            n, b = SD.read_back_switches(label, m, want_chunk, want_backend)
            readback += n
            bad += b
            if n == 0:
                bad.append(f'{label} has no module with a chunk size or kernel backend setting')
        head = (
            f"critic settings (mode {mode_name}: chunk_size={('none' if want_chunk is None else want_chunk)} "
            f"kernel_backend={want_backend})"
        )
        if not critics:
            rep["refusals"].append(f"{head} can't be verified: no critic model is loaded in {CRITIC_MODELS_ATTR}")
        elif bad:
            rep["refusals"].append(
                f'{head} were not in effect after the design: '
                + "; ".join(bad[:6])
                + (f" (+{len(bad) - 6} more)" if len(bad) > 6 else "")
            )
    scope_word = (
        ",".join(f"{k}:{scope[k]}" for k in ("chunk_size", "kernel_backend") if scope.get(k) and scope[k] != "shipped")
        or None
    )
    return lever_record(
        "critic_switches",
        state,
        None,
        None,
        chunk_size=("none" if want_chunk is None else want_chunk) if state == "on" else None,
        kernel_backend=str(want_backend) if state == "on" else None,
        scope=scope_word,
        models=len(critics),
        readback=readback if state == "on" else None,
    )


# Error messages that mean only that an optimization was lost.
ONLY_SLOWER = re.compile(
    r"^F(1|2|5|8|11) |^F9 (?!mode exact)|ran without the|not installed|are not enabled|needs it, but|unexpectedly off"
)
# A wrong call count may mean a skipped computation, unless the optimization it maps to fell back.
MISCOUNTS = {"F1 pseudo-perplexity graph replays": "ef2_esmc_overlap", "F9 kernel calls": "ef2_stepgraph"}


def may_be_wrong(after: dict) -> bool:
    """Return whether any error in the report may mean wrong results."""
    fell_back = {aside["name"] for aside in after["asides"]}
    unexplained = tuple(start for start, name in MISCOUNTS.items() if name not in fell_back)
    return any(r.startswith(unexplained) or not ONLY_SLOWER.search(r) for r in after["refusals"])


def lost_optimizations(after: dict) -> List[str]:
    """Describe lost optimizations, except those that the GPU or size rules out."""
    expected = ("cc_", "not_sm_", "off:anchor")
    lost = {
        aside["name"]: f"{aside['name']}: {aside['text']}"
        for aside in after["asides"]
        if not aside["reason"].startswith(expected)
    }
    for rec in after["levers"]:
        name, reason = rec["name"], str(rec["extra"].get("reason"))
        if rec["state"] == "stepped_aside" and not reason.startswith(expected):
            lost.setdefault(name, next((event for event in after["events"] if name in event), f"{name}: {reason}"))
        elif rec["served"] and (refused := rec["extra"].get("refused", "")).startswith("tx_sm90a:"):
            lost[name] = f"{name} couldn't load its fastest kernel ({refused})"
    return after["refusals"] + list(lost.values())


def collect_after(
    mode_name: str,
    BD,
    app,
    counter: Optional[KernelCounter],
    log_text: str,
    agk=None,
    n_tokens: Optional[int] = None,
    pppl_stats_fn=None,
    n_steps: Optional[int] = None,
    critic_switches: Optional[Dict[str, Any]] = None,
    user_switches: Optional[Dict[str, Any]] = None,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """Check after the loop that the mode's optimizations ran, and build the report.

    The user's --chunk-size and --kernel-backend override the mode's values.
    """
    from . import fastkit as FK, settings as S
    from .modes import MODES

    kit = MODES[mode_name].kit_switch
    comp = FK.COMPOSITION[kit]
    off = tuple(getattr(BD, "_LEVERS_OFF", None) or ())
    aside = dict(getattr(BD, "_KIT_ASIDE", None) or {})
    user = {
        k: v
        for k, v in dict(
            user_switches if user_switches is not None else (getattr(BD, "_USER_SWITCHES", None) or {})
        ).items()
        if k in ("chunk_size", "kernel_backend")
    }
    user_chunk = user.get("chunk_size", S.CHUNK_SHIPPED)  # The user's --chunk-size, which applies to every model.

    moff = FK.mode_off(kit)  # Optimizations that this mode disables.

    def on(name: str) -> bool:
        return name not in off and name not in moff

    rep: Dict[str, Any] = {
        "mode": mode_name,
        "kit": kit,
        "refusals": [],
        "asides": [],
        "events": [],
        "levers": [],
        "ablated": list(off),
        "mode_off": list(moff),
        "aside": aside,
        "user_switches": {k: S.user_switch_word(k, v) for k, v in user.items()},
        "batch_size": int(batch_size or 1),
    }

    def stand_aside(name: str, code: str, reason: str, text: str) -> str:
        """Record an optimization that fell back for a stated reason, and return the reason."""
        rep["asides"].append({"name": name, "code": code, "reason": reason, "text": text})
        rep["events"].append(f'{code} {name} fell back ({reason}): {text}')
        return reason

    lines = fastkit_lines(log_text)
    rep["fastkit_lines"] = lines
    if not lines:
        rep["refusals"].append("missing: the log has no 'fast kit:' line, so the optimizations were not enabled")
    toks = getattr(app, "_fast_kit_tokens", None)
    pool_wanted = FK.trunk_pool_wanted(kit, n_tokens if n_tokens is not None else (toks or 0)) and on("ef2_stepgraph")
    want_chunk = comp["chunk"] if on("chunk") else None  # None (unchunked) when `chunk` is disabled.
    if user_chunk != S.CHUNK_SHIPPED:
        want_chunk = user_chunk
    models = list(getattr(app, "inversion_models", {}).values())
    L = rep["levers"]

    def opt(modname):
        try:
            return __import__(modname)
        except Exception:  # noqa: BLE001  # Treat a module that fails to import as not installed.
            return None

    sgm, trm, bcm, lzm, pbm, spm, rpm, ovm, lpm, ppm, flm, hsm, t16m, gsm = (
        opt(n)
        for n in (
            "ef2_stepgraph", "ef2_trimul", "ef2_bwd_ckpt", "ef2_lazy_structure", "ef2_pairbias_attn",
            "ef2_sampler_graph", "ef2_esmc_rope", "ef2_esmc_overlap", "ef2_loop_prep", "ef2_loop_pppl", "ef2_fused_ln",
            "ef2_esmc_hoist", "ef2_t16_transition", "ef2_kd3_gemmswiglu",
        )
    )
    per_model = []
    for name, m in getattr(app, "inversion_models", {}).items():
        cfg = getattr(m, "_agk_cfg", None)
        eeg = getattr(getattr(m, "_esmc", None), "_eeg", None)
        pool = sgm.stats(m) if sgm is not None else None
        th = m.__dict__.get("_ef2_trimul_handle") if hasattr(m, "__dict__") else None
        plan = getattr(m, "_bwd_ckpt", None)
        chunks = chunk_attrs(m)
        head = getattr(m, "confidence_head", None)
        entry = {
            "model": name,
            "agk": (
                agk.describe(cfg) if agk is not None and cfg is not None else ("stock" if cfg is None else str(cfg))
            ),
            "trimul": (
                {
                    "variant": th.variant,
                    **dict(th.stats),
                    "gemm": (getattr(th, "gemm", "") or None),
                }
                if th is not None
                else None
            ),
            "trimul_kernel": (th.variant if th is not None else (getattr(cfg, "trimul", None) or "stock")),
            "nosave": (
                lambda nh: (
                    {
                        "on": bool(nh.on),
                        "word": nh.word,
                        "row": nh.row,
                        "reason": nh.reason or None,
                        **dict(nh.stats),
                        "refused": (",".join("%s:%s" % kv for kv in nh.refused.items()) or None),
                        "canary": nh.canary or None,
                        "tier_fast": (getattr(nh, "tier_fast", None) or "unasked"),
                    }
                    if nh is not None
                    else None
                )
            )(m.__dict__.get("_ef2_nosave_handle") if hasattr(m, "__dict__") else None),
            "skip_unused_confidence": hasattr(m, "_agk_orig_model_forward"),
            "esmc_graph": dict(eeg.stats) if eeg is not None else None,
            "trunk_graph_pool": pool,
            "bwd_ckpt": (dict(plan) if isinstance(plan, dict) else None),
            "lazy_structure": (lzm.stats(m) if lzm is not None and hasattr(m, "_els_orig_forward") else None),
            "bf16_confidence": bool(head is not None and hasattr(head, "_bc_orig_forward")),
            "pairbias_attn": (
                dict(m._pba_state.stats, variant=m._pba_state.variant) if hasattr(m, "_pba_state") else None
            ),
            "sampler_graph": (
                dict(
                    m._sg_state.stats,
                    **(
                        {"last_failure": m._sg_state.last_failure} if getattr(m._sg_state, "last_failure", None) else {}
                    ),
                )
                if hasattr(m, "_sg_state")
                else None
            ),
            "chunk_attrs": chunks,
            "chunk_size": chunk_value(chunks),
        }
        per_model.append(entry)
        # Check the model's trunk config against the mode's.
        want_tr = comp["transition"] if on("agk_transition") else None
        want_tm = comp["trimul"] if on("trimul") else "stock"
        want_agk_tm = "bmm2" if want_tm == "bmm2" else None
        if cfg is None or cfg.trimul != want_agk_tm or cfg.transition != want_tr:
            rep["refusals"].append(
                f"{name}: mode {mode_name} expects the trunk config trimul={want_agk_tm} "
                f"transition={want_tr}, got {entry['agk']}"
            )
        if want_tm == "fused":
            if th is None or th.variant != "fused":
                rep["refusals"].append(
                    f"F9 {name}: mode {mode_name} ran without the fused triangle multiplication (ef2_trimul "
                    f"handle {entry['trimul']})"
                )
        elif want_tm == "bmm2":
            if th is not None:
                rep["refusals"].append(
                    f'{name}: mode {mode_name} should use only bmm2, but ef2_trimul variant '
                    f'{th.variant!r} is also enabled'
                )
        elif th is not None:
            rep["refusals"].append(
                f'{name}: trimul is turned off in mode {mode_name}, but ef2_trimul variant {th.variant!r} is enabled'
            )
        if comp["chunk"] != FK.CHUNK_PINNED or user_chunk != S.CHUNK_SHIPPED:
            whose = (
                f"the user's --chunk-size {S.chunk_size_word(user_chunk)}"
                if user_chunk != S.CHUNK_SHIPPED
                else ("`chunk` ablated" if not on("chunk") else f"the mode's {want_chunk}")
            )
            if want_chunk is None:
                if entry["chunk_size"] is not None:
                    rep["refusals"].append(
                        f"{name}: mode {mode_name} ran with chunk size {entry['chunk_size']}, but no chunking "
                        f"was expected with {whose}"
                    )
            elif not chunks:
                rep["refusals"].append(
                    f"{name}: the chunk size can't be verified in mode {mode_name}, because the model "
                    "has no chunk size attribute"
                )
            elif entry["chunk_size"] != want_chunk:
                rep["refusals"].append(
                    f"{name}: mode {mode_name} ran with chunk size {entry['chunk_size']!r} "
                    f"instead of {whose} ({chunks})"
                )
        if plan is None:
            if on("ef2_bwd_ckpt"):
                rep["refusals"].append(f'F5 {name}: the memory plan (ef2_bwd_ckpt) is not enabled')
        elif plan.get("forced"):
            rep["refusals"].append(f"F5 {name}: the checkpoint policy was forced ({plan.get('policy')}), not planned")
        elif comp.get("ckpt") == "floor" and not (
            plan.get("policy") == "block" and plan.get("reason") == "memory_floor"
        ):
            rep["refusals"].append(
                f"F5 {name}: mode {mode_name} should checkpoint every pair block (policy=block reason=memory_floor), "
                f"but ran with policy={plan.get('policy')} reason={plan.get('reason')} "
                f"kept_per_pass={plan.get('kept_per_pass')}"
            )
        elif comp.get("ckpt") != "floor" and (plan.get("reason") == "memory_floor" or plan.get("floor")):
            rep["refusals"].append(
                f"F5 {name}: mode {mode_name} should use the available GPU memory, but ran with the minimum-memory "
                f"plan (policy={plan.get('policy')} reason={plan.get('reason')})"
            )
        entry["trunk_graph_aside"] = None
        if pool_wanted:
            if pool is None:
                rep["refusals"].append(
                    f"F8 {name}: the trunk's CUDA graphs are not enabled ({mode_name}, {toks} tokens "
                    f"<= {FK.POOL_MAX_TOKENS})"
                )
            else:
                if not pool.get("active", True):
                    rep["refusals"].append(
                        f"F8 {name}: the trunk's CUDA graphs were bypassed, because its forward was "
                        "replaced after they were enabled"
                    )
                words = []  # Reasons the pool fell back to the eager trunk.
                if pool.get("disabled_reason"):
                    words.append("disabled:" + str(pool["disabled_reason"]).split(":")[0].strip().replace(" ", "_"))
                if pool.get("eager", 0):
                    words.append(f"eager:{pool['eager']}")
                # A model that the loop never ran has no captured slots.
                if pool.get("steps", 0) and (pool.get("slots") != pool.get("n_slots") or pool.get("recaptures", 0)):
                    words.append(
                        f"slots:{pool.get('slots')}/{pool.get('n_slots')}"
                        + (f",recaptures:{pool['recaptures']}" if pool.get("recaptures", 0) else "")
                    )
                if words:
                    entry["trunk_graph_aside"] = stand_aside(
                        "ef2_stepgraph",
                        "F8",
                        ",".join(words),
                        f"{name}: {pool.get('eager', 0)} trunk pass(es) ran without CUDA graphs "
                        f"({pool.get('disabled_reason') or 'no error'}; {pool.get('slots')}/{pool.get('n_slots')} "
                        f"slots after {pool.get('steps', 0)} step(s), recaptures {pool.get('recaptures', 0)})",
                    )
        elif pool is not None:
            rep["refusals"].append(
                f"{name}: mode {mode_name} should not use the trunk's CUDA graphs at {toks} tokens, but has "
                f"{pool.get('slots')}/{pool.get('n_slots')} slots"
            )
        if entry["bf16_confidence"] != bool(comp["bf16_confidence"] and on("ef2_bf16_confidence")):
            rep["refusals"].append(
                f"{name}: the bf16 confidence head is unexpectedly "
                f"{('on' if entry['bf16_confidence'] else 'off')} in mode {mode_name}"
            )
        if not entry["skip_unused_confidence"] and on("skip_unused_confidence"):
            rep["refusals"].append(f"{name}: skip-unused-confidence not installed")
        if entry["lazy_structure"] is None and on("ef2_lazy_structure"):
            rep["refusals"].append(f"{name}: ef2_lazy_structure not installed")
        sg = entry["sampler_graph"]
        if (sg is None and on("ef2_sampler_graph")) or (entry["pairbias_attn"] is None and on("ef2_pairbias_attn")):
            rep["refusals"].append(
                f"{name}: the sampler's optimizations are not enabled (sampler_graph {sg is not None}, pairbias_attn "
                f"{entry['pairbias_attn'] is not None})"
            )
        elif sg is not None and (sg.get("capture_failed", 0) or sg.get("mismatch", 0)):
            # Sampler calls with a failed capture or mismatched inputs ran eagerly.
            entry["sampler_aside"] = stand_aside(
                "ef2_sampler_graph",
                "F11",
                ",".join(f"{k}:{sg[k]}" for k in ("capture_failed", "mismatch") if sg.get(k)),
                f"{name}: sampler graph capture_failed={sg.get('capture_failed')} mismatch={sg.get('mismatch')}; "
                "those samples used the original sampler"
                + (f" (last_failure={sg['last_failure']})" if sg.get("last_failure") else ""),
            )
        elif sg is not None and sg.get("capture_retries", 0):
            rep["events"].append(
                f"F11 {name}: sampler graph capture_retries={sg['capture_retries']}; a capture ran out of GPU memory "
                "and succeeded after empty_cache"
            )
    rep["models"] = per_model
    m0 = per_model[0] if per_model else {}
    # Build one status record per optimization, taking per-model stats from the first inversion model.
    plan = m0.get("bwd_ckpt") or {}
    # In `exact`, the memory estimate assumes no chunking even if the user sets --chunk-size.
    plan_row = (
        f"{plan.get('kernels')}(unchunked-priced)"
        if plan
        and comp["chunk"] == FK.CHUNK_PINNED
        and isinstance(user_chunk, int)
        and not isinstance(user_chunk, bool)
        else None
    )
    L.append(
        lever_record(
            "ef2_bwd_ckpt",
            "on" if plan else "off",
            None,
            None,
            policy=plan.get("policy"),
            reason=plan.get("reason"),
            kept_per_pass=(f"{plan.get('kept_per_pass')}/{plan.get('n_blocks')}" if plan else None),
            kernels=plan.get("kernels"),
            copies=plan.get("copies"),
            est_peak_gib=plan.get("est_peak_gib"),
            budget_gib=plan.get("budget_gib"),
            base_gib=plan.get("base_gib"),
            plan_row=plan_row,
        )
    )
    ks = None
    if counter is not None:
        cfg0 = getattr(models[0], "_agk_cfg", None) if models else None
        ks = counter.summary(
            getattr(cfg0, "trimul", None),
            getattr(cfg0, "transition", None),
            [m.__dict__.get("_ef2_trimul_handle") for m in models if hasattr(m, "__dict__")],
            nosave_handles=[m.__dict__.get("_ef2_nosave_handle") for m in models if hasattr(m, "__dict__")],
        )
        rep["kernels"] = ks
    th = m0.get("trimul")
    tm_kernel = m0.get("trimul_kernel", "stock")
    tm_served = (
        th.get("served")
        if th and th["variant"] == "fused"
        else ((ks["kernel_calls"].get("trimul_with_residual_frozen") if ks else None) if tm_kernel == "bmm2" else None)
    )
    L.append(
        lever_record(
            "trimul",
            "on" if tm_kernel != "stock" else "off",
            tm_served,
            ({"stock_path": th["fallback"]} if th and th.get("fallback") else None),
            kernel=tm_kernel,
            gemm=((th or {}).get("gemm") if th and th["variant"] == "fused" else None),
        )
    )
    if comp.get("nosave_fwd"):  # Forward-only kernel for the first pass of checkpointed blocks.
        ns = m0.get("nosave")
        if ns is None:
            L.append(
                lever_record("ef2_trimul_nosave", "off", None, None, reason=(aside.get("ef2_trimul_nosave") or None))
            )
            if on("ef2_trimul_nosave"):
                rep["refusals"].append(f'ef2_trimul_nosave: mode {mode_name} needs it, but it was never enabled')
        elif not ns["on"]:  # The optimization fell back at startup with a stated reason, which is not an error.
            L.append(
                lever_record(
                    "ef2_trimul_nosave",
                    "stepped_aside",
                    None,
                    None,
                    word=ns["word"],
                    reason=ns["reason"],
                    refused=ns["refused"],
                    tier_fast=ns.get("tier_fast"),
                )
            )
            rep["events"].append(f"F11 ef2_trimul_nosave is off: {ns['reason']}")
        else:
            L.append(
                lever_record(
                    "ef2_trimul_nosave",
                    "on",
                    ns.get("served"),
                    ({"inner": ns["inner"]} if ns.get("inner") else None),
                    word=ns["word"],
                    row=ns["row"],
                    first_pass=ns.get("first_pass"),
                    recompute=ns.get("recompute"),
                    refused_calls=(ns.get("refused_calls") or None),
                    refused=ns["refused"],
                    canary=ns["canary"],
                    tier_fast=ns.get("tier_fast"),
                )
            )
            if ns.get("refused_calls"):
                rep["events"].append(
                    f"F11 ef2_trimul_nosave: {ns['refused_calls']} unsupported call(s) used the standard "
                    f"forward ({ns['refused']})"
                )
    if user_chunk != S.CHUNK_SHIPPED:  # The user's --chunk-size overrides the kit's chunk size.
        L.append(
            lever_record(
                "chunk",
                "user",
                None,
                None,
                size=S.chunk_size_word(m0.get("chunk_size")),
                models=len(models) or None,
                yielded=(
                    S.chunk_size_word(comp["chunk"] if on("chunk") else None)
                    if comp["chunk"] != FK.CHUNK_PINNED
                    else None
                ),
            )
        )
        rep["events"].append(
            f'chunk: every model uses --chunk-size {S.chunk_size_word(user_chunk)}'
            + (
                (
                    f" instead of this mode's {S.chunk_size_word(comp['chunk'] if on('chunk') else None)} "
                    f"({aside.get('chunk') or 'fastkit.enable'})"
                )
                if comp["chunk"] != FK.CHUNK_PINNED
                else ' (as in --mode off with that flag)'
            )
        )
    elif comp["chunk"] != FK.CHUNK_PINNED:
        L.append(
            lever_record(
                "chunk",
                "on" if m0.get("chunk_size") is not None else "off",
                None,
                None,
                size=m0.get("chunk_size"),
                models=len(models) or None,
            )
        )
    tr_kernel = comp["transition"] if on("agk_transition") else None
    L.append(
        lever_record(
            "agk_transition",
            "on" if tr_kernel else "off",
            (ks["kernel_calls"].get("transition_refround") if ks else None),
            None,
            kernel=tr_kernel,
        )
    )
    # Single-kernel forward for the pair transition.
    t16_asked = comp.get("transition_fwd") == "t16" and bool(tr_kernel) and on("ef2_t16_transition")
    t16 = None
    if t16m is not None and t16_asked:
        try:
            t16 = t16m.describe()
        except Exception:  # noqa: BLE001
            t16 = None
    rep["t16_transition"] = dict(t16) if t16 else None
    if t16_asked:
        kw = dict((t16 or {}).get("kernel") or {})
        L.append(
            lever_record(
                "ef2_t16_transition",
                (t16 or {}).get("state", "off"),
                (t16 or {}).get("served"),
                (t16 or {}).get("fallback") or None,
                kernel=(t16 or {}).get("version"),
                reason=(t16 or {}).get("reason"),
                device=(t16 or {}).get("device"),
                cubin=kw.get("cubin"),
                regs=kw.get("regs"),
                smem=kw.get("smem"),
                arch=kw.get("arch"),
                canary=kw.get("canary"),
            )
        )
        n_tr = ks["kernel_calls"].get("transition_refround") if ks else None
        if t16 is None:
            rep["refusals"].append('F9 ef2_t16_transition: this mode needs it, but it was not imported or enabled')
        elif t16.get("state") == "on":
            if n_tr is not None and int(t16.get("served") or 0) != int(n_tr):
                rep["refusals"].append(
                    f"F9 ef2_t16_transition is enabled, but ran {t16.get('served')} of {n_tr} transition calls with "
                    f"gradients (fallbacks: {t16.get('fallback') or 'none'})"
                )
        elif t16.get("state") == "stepped_aside":
            rep["events"].append(
                f"ef2_t16_transition is off on this machine ({t16.get('reason')}: {t16.get('reason_text')}), so the "
                "Triton transition forward was used"
            )
        else:
            rep["refusals"].append('F9 ef2_t16_transition: this mode needs it, but it was never enabled')
    else:
        L.append(lever_record("ef2_t16_transition", "off"))
    # Fused W12 projection and SwiGLU for the `refround_lean` transition forward.
    gsw_asked = tr_kernel == "refround_lean" and on("ef2_kd3_gemmswiglu")
    gsw = None
    if gsm is not None and gsw_asked:
        try:
            gsw = gsm.describe()
        except Exception:  # noqa: BLE001
            gsw = None
    rep["kd3_gemmswiglu"] = dict(gsw) if gsw else None
    t16_serves = bool(t16_asked and t16 and t16.get("state") == "on") or aside.get("ef2_kd3_gemmswiglu") == "t16_serves"
    if gsw_asked and t16_serves:
        L.append(lever_record("ef2_kd3_gemmswiglu", "off", None, None, reason="t16_serves"))
    elif gsw_asked:
        L.append(
            lever_record(
                "ef2_kd3_gemmswiglu",
                (gsw or {}).get("state", "off"),
                (gsw or {}).get("served"),
                (gsw or {}).get("fallback") or None,
                kernel=((gsw or {}).get("version") if (gsw or {}).get("state") == "on" else None),
                tile=(gsw or {}).get("tile"),
                reason=(gsw or {}).get("reason"),
                cc=(gsw or {}).get("cc"),
            )
        )
        n_tr = ks["kernel_calls"].get("transition_refround") if ks else None
        if gsw is None:
            rep["refusals"].append('F9 ef2_kd3_gemmswiglu: this mode needs it, but it was not imported or enabled')
        elif gsw.get("state") == "on":
            if n_tr is not None and int(gsw.get("served") or 0) != int(n_tr):
                rep["refusals"].append(
                    f"F9 ef2_kd3_gemmswiglu is enabled, but ran {gsw.get('served')} of {n_tr} transition calls with "
                    f"gradients (fallbacks: {gsw.get('fallback') or 'none'})"
                )
        elif gsw.get("state") == "stepped_aside":
            rep["events"].append(
                f"ef2_kd3_gemmswiglu is off on this machine ({gsw.get('reason')}: {gsw.get('reason_text')}), so "
                "separate cuBLAS and SwiGLU kernels were used"
            )
        else:
            rep["refusals"].append('F9 ef2_kd3_gemmswiglu: this mode needs it, but it was never enabled')
    else:
        L.append(lever_record("ef2_kd3_gemmswiglu", "off"))
    fl = flm.stats() if flm is not None else None
    L.append(
        lever_record(
            "ef2_fused_ln",
            "on" if fl and fl.get("installed") else "off",
            (fl or {}).get("served"),
            _fb_words(fl),
            channel_major=(fl or {}).get("channel_major"),
        )
    )
    pool = m0.get("trunk_graph_pool")
    pool_aside = m0.get("trunk_graph_aside")
    sg_words: Dict[str, Any] = {}  # Report a partial fallback under `aside` and a complete one under `reason`.
    if pool and pool_aside:
        sg_words["aside" if pool.get("replays_fwd") else "reason"] = pool_aside
    L.append(
        lever_record(
            "ef2_stepgraph",
            ("off" if not pool else ("on" if (pool.get("replays_fwd") or not pool_aside) else "stepped_aside")),
            (pool or {}).get("replays_fwd"),
            ({"eager": pool["eager"]} if pool and pool.get("eager") else None),
            slots=(f"{pool.get('slots')}/{pool.get('n_slots')}" if pool else None),
            captures=(pool or {}).get("captures"),
            pool_gib=(round(pool["pool_bytes"] / 2**30, 2) if pool else None),
            rule=f"<={FK.POOL_MAX_TOKENS}" if comp["pool"] else "never",
            **sg_words,
        )
    )
    L.append(lever_record("skip_unused_confidence", "on" if m0.get("skip_unused_confidence") else "off"))
    lz = m0.get("lazy_structure")
    L.append(
        lever_record(
            "ef2_lazy_structure",
            "on" if lz is not None else "off",
            (lz or {}).get("deferred"),
            ({"eager": lz["eager"]} if lz and lz.get("eager") else None),
            materialized=(lz or {}).get("materialized"),
        )
    )
    L.append(lever_record("ef2_bf16_confidence", "on" if m0.get("bf16_confidence") else "off"))
    pb = m0.get("pairbias_attn")
    L.append(
        lever_record(
            "ef2_pairbias_attn",
            "on" if pb else "off",
            (pb or {}).get("served"),
            _fb_words(pb),
            variant=(pb or {}).get("variant"),
            computed=(pb or {}).get("computed"),
        )
    )
    sg = m0.get("sampler_graph")
    sg_aside = m0.get("sampler_aside")
    L.append(
        lever_record(
            "ef2_sampler_graph",
            ("off" if not sg else ("on" if (sg.get("replays") or not sg_aside) else "stepped_aside")),
            (sg or {}).get("replays"),
            (
                {k: sg[k] for k in ("eager", "capture_failed", "capture_retries", "mismatch") if sg.get(k)}
                if sg
                else None
            ),
            captures=(sg or {}).get("captures"),
            samples=(sg or {}).get("samples"),
            **({("aside" if sg.get("replays") else "reason"): sg_aside} if sg and sg_aside else {}),
        )
    )
    # ESMC forward graph, shared by the inversion models.
    eegs = [getattr(getattr(m, "_esmc", None), "_eeg", None) for m in models]
    eeg = next((g for g in eegs if g is not None), None)
    eeg_aside = None
    if eeg is None:
        if on("ef2_esmc_graph"):
            rep["refusals"].append('F2 the CUDA graph for the ESMC forward is not enabled')
    else:
        rep["esmc_graph"] = dict(eeg.stats)
        if eeg.stats.get("eager", 0) > 0:  # Calls with inputs the graph does not support ran the eager forward.
            eeg_aside = stand_aside(
                "ef2_esmc_graph",
                "F2",
                f"eager:{eeg.stats['eager']}",
                f"the ESMC forward ran without its CUDA graph for {eeg.stats['eager']} unsupported call(s)",
            )
        if eeg.stats.get("replays", 0) == 0 and not eeg_aside:  # Never replayed, with no stated reason.
            rep["refusals"].append('F2 the CUDA graph for the ESMC forward was never used')
    L.append(
        lever_record(
            "ef2_esmc_graph",
            ("off" if eeg is None else ("on" if (eeg.stats.get("replays", 0) or not eeg_aside) else "stepped_aside")),
            (rep.get("esmc_graph") or {}).get("replays"),
            ({"eager": rep["esmc_graph"]["eager"]} if eeg is not None and rep["esmc_graph"].get("eager") else None),
            captures=(rep.get("esmc_graph") or {}).get("captures"),
            **({("aside" if eeg.stats.get("replays", 0) else "reason"): eeg_aside} if eeg_aside else {}),
        )
    )
    hst = None
    if hsm is not None and models:
        try:
            hst = hsm.stats(models[0])
        except Exception:  # noqa: BLE001
            hst = None
    rep["esmc_hoist"] = dict(hst) if hst else None
    hoist_aside = (hst or {}).get("stepped_aside")
    hw = (lambda k: None) if hoist_aside else (lambda k: (hst or {}).get(k))
    run_aside = None
    if not hst:
        if on("ef2_esmc_hoist"):
            rep["refusals"].append('F11 ef2_esmc_hoist is not enabled')
    elif hoist_aside:
        rep["events"].append(
            f"F11 ef2_esmc_hoist is off ({hoist_aside}), so the full ESMC pass is used. Its shortened pass is only "
            f"verified on {', '.join(('sm_%d%d' % c for c in sorted(getattr(hsm, 'PROVEN_CC', {}) or {}))) or '?'}"
        )
    elif hst.get("off"):
        run_aside = stand_aside(
            "ef2_esmc_hoist",
            "F11",
            "off:" + str(hst["off"]).replace(" ", "_"),
            f"it turned itself off ({hst['off']}; fallbacks: {_fb_words(hst) or 'none'}), so the full ESMC "
            "pass was used from then on",
        )
    elif n_steps is not None and n_steps >= 2 and not hst.get("served"):
        run_aside = stand_aside(
            "ef2_esmc_hoist",
            "F11",
            "never_served",
            f"it was never used in a {n_steps}-step design (full={hst.get('full')}, fallbacks: "
            f"{_fb_words(hst) or 'none'}), so every call used the full ESMC pass",
        )
    else:
        forms = {k: v for k, v in _fb_words(hst).items() if k in ("grad", "form", "layout", "capturing")}
        if forms:
            rep["events"].append(f'F11 ef2_esmc_hoist used the full ESMC pass for these unsupported calls: {forms}')
    L.append(
        lever_record(
            "ef2_esmc_hoist",
            "off" if not hst else ("stepped_aside" if (hoist_aside or (run_aside and not hst.get("served"))) else "on"),
            (hst or {}).get("served"),
            _fb_words(hst),
            reason=(hoist_aside or (run_aside if run_aside and not hst.get("served") else None)),
            aside=(run_aside if run_aside and hst.get("served") else None),
            full=hw("full"),
            anchored=hw("anchored"),
            captures=hw("captures"),
            live=hw("live"),
            cc=(hst or {}).get("cc"),
        )
    )
    # CUDA graph of the language model for the pseudo-perplexity (pPPL) loss.
    st = None
    st_aside = None
    if pppl_stats_fn is not None:
        st = pppl_stats_fn(app.esmc_model)
        rep["pppl_graph"] = st
        if st is None:
            if on("ef2_pppl_graph"):
                rep["refusals"].append('F1 the pseudo-perplexity graph is not enabled')
        else:
            # Compute the expected numbers of captures, replays and eager calls.
            B = max(int(batch_size or 1), 1)
            n_passes = int(getattr(BD, "LM_MASK_PASSES", 4) or 4)
            rows_per_call = int(getattr(BD, "LM_LOSS_BATCH_SIZE", 128) or 128)
            rows = B * n_passes
            calls_per_step = -(-rows // rows_per_call)
            shapes = 1 if (rows <= rows_per_call or rows % rows_per_call == 0) else 2
            exp_replays = n_steps * calls_per_step if n_steps is not None else None
            exp_eager = (
                (int(getattr(eeg, "n_warmup", ESMC_GRAPH_WARMUPS)) + 1) * int(eeg.stats.get("captures", 0) or 0)
                if eeg is not None
                else None
            )
            if st.get("disabled_reason"):
                st_aside = stand_aside(
                    "ef2_pppl_graph",
                    "F1",
                    ("replay_fail:%d" % st["replay_fail"])
                    if st.get("replay_fail", 0)
                    else "disabled:" + str(st["disabled_reason"]).split(":")[0].strip().replace(" ", "_"),
                    f"the pseudo-perplexity CUDA graph was disabled ({st['disabled_reason']}), so the loss ran "
                    f"without it from then on (captures={st.get('captures')} replays={st.get('replays')} "
                    f"eager={st.get('eager')})",
                )
            else:
                if exp_replays is not None and st.get("replays", 0) != exp_replays:
                    rep["refusals"].append(
                        f"F1 pseudo-perplexity graph replays {st.get('replays')} != {exp_replays} ({n_steps} design "
                        f"steps x {calls_per_step} call(s) per step)"
                    )
                if st.get("captures", 0) != shapes:
                    rep["refusals"].append(
                        f"F1 pseudo-perplexity graph captures {st.get('captures')} != {shapes} (one per input shape)"
                    )
                if exp_eager is not None and st.get("eager", 0) != exp_eager:
                    rep["refusals"].append(
                        f"F1 pseudo-perplexity graph eager calls {st.get('eager')} != {exp_eager} (only capturing the "
                        "ESMC graph should cause any)"
                    )
            rep["events"].append(
                f"F1 pseudo-perplexity graph captures={st.get('captures')} replays={st.get('replays')} "
                f"eager={st.get('eager')} (expected {shapes} / {exp_replays} / "
                f"{(exp_eager if exp_eager is not None else 'not checked: no ESMC forward graph')}: B={B}; eager "
                "calls come from capturing the ESMC graph)"
            )
    L.append(
        lever_record(
            "ef2_pppl_graph",
            ("off" if not st else ("on" if (st.get("replays") or not st_aside) else "stepped_aside")),
            (st or {}).get("replays"),
            None,
            captures=(st or {}).get("captures"),
            **({("aside" if st.get("replays") else "reason"): st_aside} if st and st_aside else {}),
        )
    )
    # Rotary embedding optimization on the ESMC trunks.
    rope = [getattr(rpm.handle(h), "__dict__", {}) for h in FK.esmc_trunks(app)] if rpm is not None else []
    rope = [r for r in rope if r.get("stats") is not None]
    r_served = sum(int(r["stats"].get("served", 0)) for r in rope)
    r_fb: Dict[str, int] = {}
    for r in rope:
        for k, v in _fb_words(r["stats"]).items():
            r_fb[k] = r_fb.get(k, 0) + v
    L.append(
        lever_record(
            "ef2_esmc_rope",
            "on" if rope else "off",
            r_served,
            r_fb,
            trunks=len(rope) or None,
            modules=sum(len(r.get("modules") or []) for r in rope) or None,
        )
    )
    if not rope:
        if on("ef2_esmc_rope"):
            rep["refusals"].append('F11 ef2_esmc_rope is not enabled')
    elif r_served == 0:  # Every call took upstream's rotary path.
        rep["events"].append(
            f"F11 ef2_esmc_rope is enabled on {len(rope)} model(s), but every call used the original "
            f"code ({r_fb or 'no calls'})"
        )
    prep = lpm.stats(BD) if lpm is not None else {}
    prep_words: List[str] = []  # Reasons that ef2_loop_prep disabled parts of itself.
    if not prep:
        if on("ef2_loop_prep"):
            rep["refusals"].append('F11 ef2_loop_prep is not enabled')
    else:
        defects = {k: prep.get(k) for k in ("mismatch", "fallback_anchor", "fallback_signature") if prep.get(k)}
        if defects:
            prep_words.append(
                stand_aside(
                    "ef2_loop_prep",
                    "F11",
                    ",".join(f"{k.replace('fallback_', '')}:{v}" for k, v in defects.items()),
                    f'its faster feature pass was turned off ({defects}), so the original code was used from then on',
                )
            )
        forms = {k: prep.get(k) for k in ("fallback_no_esmc", "fallback_lm_mask") if prep.get(k)}
        if forms:
            rep["events"].append(
                f'F11 ef2_loop_prep used the original language model code for these unsupported calls: {forms}'
            )
        if prep.get("splice_off", 0):
            prep_words.append(
                stand_aside(
                    "ef2_loop_prep",
                    "F11",
                    f"splice_off:{prep['splice_off']}",
                    'the reused target features did not match freshly computed ones, so all features '
                    'were recomputed from then on',
                )
            )
        if prep.get("pin_failed"):
            prep_words.append(
                stand_aside(
                    "ef2_loop_prep",
                    "F11",
                    "pin_failed",
                    f"the driver refused pinned memory ({prep['pin_failed']}), so {prep.get('fallback_pageable')} "
                    "uploads used ordinary memory",
                )
            )
    L.append(
        lever_record(
            "ef2_loop_prep",
            ("off" if not prep else ("on" if (prep.get("served") or not prep_words) else "stepped_aside")),
            prep.get("served"),
            _fb_words(prep),
            early=prep.get("early"),
            late=prep.get("late"),
            memo_hits=prep.get("memo_hits"),
            pinned=prep.get("pinned"),
            anchored=prep.get("anchored"),
            mismatch=prep.get("mismatch"),
            spliced=prep.get("spliced"),
            splice_off=prep.get("splice_off"),
            **({("aside" if prep.get("served") else "reason"): ",".join(prep_words)} if prep_words else {}),
        )
    )
    pq = ppm.stats(BD) if ppm is not None else {}
    pq_on = bool(pq) and getattr(BD, "_ef2_loop_pppl", None) is not None
    L.append(
        lever_record(
            "ef2_loop_pppl",
            "on" if pq_on else "off",
            pq.get("served") if pq_on else None,
            None,
            checked=pq.get("checked") if pq_on else None,
            first_read=pq.get("first_read") if pq_on else None,
        )
    )
    if not pq_on:
        if on("ef2_loop_pppl"):
            rep["refusals"].append('F11 ef2_loop_pppl is not enabled')
    ov = getattr(BD, "_ef2_esmc_overlap", None)
    ovs = dict(ov.stats) if ov is not None else {}
    ov_aside = None
    if ov is None:
        if on("ef2_esmc_overlap"):
            rep["refusals"].append('F11 ef2_esmc_overlap is not enabled')
    elif any(str(k).startswith("early_failed") for k in (ovs.get("fallback") or {})):
        early = {k: v for k, v in (ovs.get("fallback") or {}).items() if str(k).startswith("early_failed")}
        ov_aside = stand_aside(
            "ef2_esmc_overlap",
            "F11",
            ",".join(f"{k}:{v}" for k, v in early.items()).replace(" ", "_"),
            f'the pseudo-perplexity loss could not start early ({early}), so it ran after the fold',
        )
    L.append(
        lever_record(
            "ef2_esmc_overlap",
            ("off" if ov is None else ("on" if (ovs.get("served") or not ov_aside) else "stepped_aside")),
            ovs.get("served"),
            _fb_words(ovs),
            computed=ovs.get("computed"),
            **({("aside" if ovs.get("served") else "reason"): ov_aside} if ov_aside else {}),
        )
    )
    L.append(
        lever_record(
            "featurisation_cache",
            "on" if getattr(BD, "_FEATURE_CACHE", None) is not None else "off",
            None,
            None,
            entries=len(getattr(BD, "_FEATURE_CACHE", {}) or {}),
        )
    )
    L.append(critic_census(app, critic_switches, rep, mode_name))
    for rec in L:  # Optimizations disabled by ablation or by the mode must not have run.
        if rec["name"] in off:
            if rec["state"] == "on":
                rep["refusals"].append(
                    f"{rec['name']}: turned off by {FK.LEVERS_OFF_VAR}, but was on after the design ({rec})"
                )
            rec["state"] = "ablated"
        elif rec["name"] in moff:
            if rec["state"] != "off":
                rep["refusals"].append(
                    f"{rec['name']}: should be off in mode {mode_name}, but was {rec['state']} after the design ({rec})"
                )
            rec["state"] = "off"
            rec["extra"] = {**(rec.get("extra") or {}), "reason": f"mode:{mode_name}"}
    # Check torch.bmm(out_dtype=) support after the loop.
    if agk is not None and comp["transition"] and on("agk_transition"):
        rep["bmm_out_dtype"] = getattr(agk, "_HAS_BMM_OUT_DTYPE", None)
        cfg0 = getattr(models[0], "_agk_cfg", None) if models else None
        eo = getattr(cfg0, "einsum_out_dtype", None)
        if eo == "fp32":  # Only an fp32 einsum_out_dtype calls bmm with `out_dtype`.
            if rep["bmm_out_dtype"] is not True:
                rep["refusals"].append(
                    f"F3 _HAS_BMM_OUT_DTYPE is {rep['bmm_out_dtype']!r} after the loop "
                    "(k/ef2_autograd_kernels.py:54-67)"
                )
        else:
            rep["events"].append(
                f"F3 check skipped: einsum_out_dtype={eo!r} doesn't need torch.bmm(out_dtype=); "
                f"flag={rep['bmm_out_dtype']!r}"
            )
    # Check that the kit was enabled for this run's token count.
    rep["fast_kit_tokens"] = toks
    if n_tokens is not None and toks != n_tokens:
        rep["refusals"].append(f'F7 the optimizations were set up for {toks!r} tokens, but this design has {n_tokens}')
    # Kernel call accounting.
    if ks is not None:
        if (
            (comp["transition"] and on("agk_transition")) or (comp["trimul"] in ("bmm2", "fused") and on("trimul"))
        ) and not ks["applied"]:
            rep["refusals"].append(
                f"F9 kernel calls {ks['kernel_calls']} != expected {ks['expected']} (bf16 block calls with gradients: "
                f"{ks['block_calls']['grad_bf16']})"
            )
        if not comp["transition"] and comp["trimul"] == "stock" and any(v for v in ks["kernel_calls"].values()):
            rep["refusals"].append(f"F9 mode exact ran kernels that belong to mode fast: {ks['kernel_calls']}")
        rep["events"].append(
            "F9 block calls without gradients or not in bf16, which always use the original code: "
            f"{ks['block_calls']['other']}"
        )
    g = getattr(BD, "_STATE_GUARD", None)
    try:
        rep["state_guard"] = g.summary() if g is not None else None
    except Exception as e:
        rep["state_guard"] = f"summary failed: {e}"
    if g is None:
        rep["refusals"].append("F10 no state guard was created (the kit did not enable)")
    names: List[str] = []
    for a_ in rep["asides"]:
        if a_["name"] not in names:
            names.append(a_["name"])
    rep["fallback"] = [
        r for r in rep["refusals"] if r.startswith(("F1 ", "F2 ", "F3 ", "F5 ", "F7 ", "F8 ", "F9 ", "F11 "))
    ] + [
        f'{n} fell back: ' + "; ".join(f"{a_['reason']} ({a_['text']})" for a_ in rep["asides"] if a_["name"] == n)
        for n in names
    ]
    rep["applied"] = not rep["refusals"]
    return rep
