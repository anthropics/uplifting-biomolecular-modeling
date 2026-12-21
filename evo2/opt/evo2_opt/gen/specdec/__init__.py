# Restates code from Evo 2's models.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): generate() uses speculative sampling.
"""Speculative sampling for Evo 2 in mode `fast`, with `evo2_1b_base` as the draft model.

Follows Leviathan et al. 2023; Chen et al. 2023. The target checks k drafted tokens in one cached
call, using vortex's top_k / top_p / temperature transform. Each emitted token is an exact sample
from the target's distribution, but a seed does not reproduce upstream's sequence.
"""

import os
import shlex
import sys
import time
import traceback

from evo2_opt import without_secrets
from evo2_opt._interrupts import from_signal_handler
from evo2_opt._oom import is_oom
from evo2_opt.gen._chain import chain_install, chain_next, chain_uninstall

from . import core, graph

TAG = core.TAG
LEVER = "specdec"
DRAFT_NAME = "evo2_1b_base"
K = 6  # Drafted tokens per target call.
WEIGHTS_ENV = "EVO2_OPT_WEIGHTS"
# Minimum batch size and maximum total prompt tokens for running equal-length batches without the draft model.
BATCH_FROM, BATCH_TOKENS = 4, 4096
__all__ = [
    "install", "arm", "remove", "status", "Handle", "SpecDecRefused", "locate_draft", "TAG", "LEVER",
    "DRAFT_NAME", "K", "core",
]


class SpecDecRefused(RuntimeError):
    """Raised when no draft checkpoint is found for a target loaded from a local path."""


def _say(word, reason, log=None):
    print(f"{TAG} {word}: {without_secrets(reason)}", file=log or sys.stderr, flush=True)


def locate_draft(target_local_path, pins):
    """Return (path, source) for the draft checkpoint.

    A None path means upstream downloads it.
    """
    fn = ((pins.get("checkpoints") or {}).get(DRAFT_NAME) or {}).get("file", DRAFT_NAME + ".pt")
    cands = []
    if target_local_path:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(target_local_path)), fn))
    if os.environ.get(WEIGHTS_ENV):
        cands.append(os.path.join(os.environ[WEIGHTS_ENV], fn))
    for c in cands:
        if os.path.isfile(c):
            return c, "next to the main model's checkpoint" if target_local_path and c == cands[
                0
            ] else f"${WEIGHTS_ENV}"
    if not target_local_path:
        return None, "downloaded from Hugging Face (no local_path was given)"
    raise SpecDecRefused(
        f"could not find {fn} next to {target_local_path}"
        + (f" or in ${WEIGHTS_ENV}" if os.environ.get(WEIGHTS_ENV) else "")
        + ". To download it, run: bash run.sh install --weights "
        f"{shlex.quote(os.path.dirname(os.path.abspath(target_local_path)))} --model_name {DRAFT_NAME}"
    )


def _check_pin(path, pins, log):
    """Check the draft's sha256 against the pin and warn on a mismatch."""
    from evo2_opt.weights import sha256_file

    want = ((pins.get("checkpoints") or {}).get(DRAFT_NAME) or {}).get("sha256")
    got = sha256_file(path)
    rec = {"path": path, "sha256": got, "pinned": want, "matches": got == want}
    if want is None:
        _say(
            "WARNING",
            f"Cannot verify {path} (SHA-256 {got}), because no checksum is known for {DRAFT_NAME}. Using it "
            "as the draft model anyway.",
            log,
        )
    elif got != want:
        _say(
            "WARNING",
            f"{path} has an unexpected SHA-256 checksum for {DRAFT_NAME} (got {got}, expected {want}). Using it as "
            "the draft model anyway. The draft model affects speed, but not the distribution of sampled tokens.",
            log,
        )
    return rec


class Handle:
    name = LEVER

    def __init__(self, evo2_model, draft, record, log):
        self.model, self.draft, self.record, self.log = evo2_model, draft, record, log
        self.target_graph = None
        self._hook = self._prev = None

    def generate(self, prompt_seqs, **kw):
        out = core.generate(
            self.model, self.draft, prompt_seqs, k=self.record["k"], progress=self.record["progress"], **kw
        )
        self.record["calls"] += 1
        self.record["last_call"] = [
            {
                kk: r[kk]
                for kk in (
                    "prompt_len", "n_tokens", "k", "greedy", "rounds", "target_calls", "acceptance_per_test",
                    "alpha_expected", "accepted_per_proposed", "tokens_per_target_call", "decode_tok_s", "events",
                )
            }
            for r in out.speculative
        ]
        return out

    def _free_decode_states(self):
        """Free decode states and graphs that would otherwise stay on the GPU."""
        for ctx in (getattr(core._striped(self.model), "_hyenafuse_ctx", None) or {}).values():
            ctx.ss = ctx.si = ctx.ss_alt = ctx.si_alt = None
        if self.target_graph is not None:
            self.target_graph.runner._drop_graphs()

    def _install_generate_hook(self):
        """Hook `generate` on the instance, with the signature as in evo2/models.py:146."""

        def generate(
            prompt_seqs,
            n_tokens=500,
            temperature=1.0,
            top_k=4,
            top_p=1.0,
            batched=True,
            cached_generation=True,
            verbose=1,
            force_prompt_threshold=None,
        ):
            kwargs = dict(
                n_tokens=n_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                batched=batched,
                cached_generation=cached_generation,
                verbose=verbose,
                force_prompt_threshold=force_prompt_threshold,
            )
            if (
                batched
                and cached_generation
                and force_prompt_threshold is None
                and len(prompt_seqs) >= BATCH_FROM
                and len(set(map(len, prompt_seqs))) == 1
            ):
                if sum(map(len, prompt_seqs)) <= BATCH_TOKENS:
                    _say(
                        "NOTE",
                        f"A batch of {BATCH_FROM} or more prompts runs as in exact mode, which is faster "
                        "than using the draft model.",
                        self.log,
                    )
                    try:
                        return chain_next(self.model, self._prev, prompt_seqs, attr="generate", **kwargs)
                    except Exception as error:
                        if not is_oom(error):
                            raise
                        traceback.clear_frames(error.__traceback__)  # Free the failed call's tensors.
                    finally:
                        self._free_decode_states()
                    import torch

                    torch.cuda.empty_cache()
                _say(
                    "NOTE",
                    "With the draft model, the prompts in a large batch run one at a time, which can be slower than "
                    "the original. If the batch fits in memory, use exact mode.",
                    self.log,
                )
            try:
                return self.generate(prompt_seqs, **kwargs)
            except core.Refused as exc:
                self.record["fallbacks"] += 1
                _say("FALLBACK", f"This call runs as in exact mode, without speculative sampling: {exc}.", self.log)
                return chain_next(self.model, self._prev, prompt_seqs, attr="generate", **kwargs)

        generate._evo2_gen_specdec = True
        self._hook = generate
        self._prev = chain_install(self.model, generate, attr="generate")

    def uninstall(self):
        remove(self.model, log=self.log)


def install(evo2_model, *, local_path=None, draft=None, log=None):
    """Enable speculative sampling on a constructed Evo2 model and return a Handle."""
    from evo2_opt import pins as P
    from evo2_opt import gen as G

    log = log or sys.stderr
    tsh = core._striped(evo2_model)
    existing = getattr(tsh, "_evo2_gen_specdec_handle", None)
    if existing is not None:
        return existing
    pins = P.load()
    record = {
        "lever": LEVER,
        "armed": False,
        "k": K,
        "calls": 0,
        "fallbacks": 0,
        "draft": None,
        "t_install": time.time(),
        "progress": {"prompt": 0, "emitted": 0, "rounds": 0},
    }
    t0 = time.perf_counter()
    if draft is None:
        try:
            path, how = locate_draft(local_path, pins)
        except SpecDecRefused as e:
            _say("WARNING", f"generate() runs as in exact mode, because the draft model could not be loaded: {e}", log)
            raise G.NotApplicable("the draft model could not be loaded") from e
        record["draft"] = {"name": DRAFT_NAME, "path": path, "located": how}
        if path is not None:
            record["draft"]["pin"] = _check_pin(path, pins, log)
        try:
            draft = core.load_draft(DRAFT_NAME, path)
        except ImportError as e:  # The draft's FP8 projections need Transformer Engine.
            why = " ".join(str(e).split("\n", 1)[0].split())
            raise G.NotApplicable(f"the draft model {DRAFT_NAME} could not be loaded ({why})") from e
        except Exception as e:
            if from_signal_handler(e):
                raise
            _say(
                "WARNING",
                "generate() runs as in exact mode, because the draft model could not be "
                f"loaded: {type(e).__name__}: {e}",
                log,
            )
            raise G.NotApplicable("the draft model could not be loaded") from e
    dsh = core._striped(draft)
    record["draft"] = dict(
        record["draft"] or {"name": DRAFT_NAME},
        devices=sorted({str(v) for v in dsh.block_idx_to_device.values()}),
        blocks=len(dsh.blocks),
        use_fp8_input_projections=bool(dsh.config.get("use_fp8_input_projections", False)),
        max_seqlen=int(dsh.config.get("max_seqlen", 8192)),
        load_s=round(time.perf_counter() - t0, 1),
    )
    record["draft"]["members"] = G.arm_members(draft, G.MEMBERS_OF["exact"], log)
    n_t = core.install_hooks(tsh)
    n_d = core.install_hooks(dsh)
    h = Handle(evo2_model, draft, record, log)
    h.target_graph = graph.adopt(evo2_model)
    if h.target_graph is not None:
        tsh._evo2_gen_specdec_targetgraph = h.target_graph
    record.update(
        armed=True, hooks={"target_layers": n_t, "draft_layers": n_d}, target_graph=h.target_graph is not None
    )
    tsh._evo2_gen_specdec_handle = h
    if hasattr(evo2_model, "generate"):
        h._install_generate_hook()
    return h


arm = install


def remove(evo2_model, log=None):
    tsh = core._striped(evo2_model)
    h = getattr(tsh, "_evo2_gen_specdec_handle", None)
    if h is None:
        return {"lever": LEVER, "armed": False, "removed": False}
    if h._hook is not None:
        chain_uninstall(evo2_model, h._hook, h._prev, tag=TAG, attr="generate")
    if h.target_graph is not None:
        h.target_graph.restore()
        tsh.__dict__.pop("_evo2_gen_specdec_targetgraph", None)
    n_t = core.remove_hooks(tsh)
    n_d = core.remove_hooks(core._striped(h.draft)) if h.draft is not None else 0
    del tsh._evo2_gen_specdec_handle
    rec = dict(h.record, armed=False, removed=True, hooks_removed={"target_layers": n_t, "draft_layers": n_d})
    tsh._evo2_gen_specdec_record = rec
    h.draft = None
    return rec


def status(evo2_model):
    tsh = core._striped(evo2_model)
    h = getattr(tsh, "_evo2_gen_specdec_handle", None)
    return h.record if h is not None else getattr(tsh, "_evo2_gen_specdec_record", {"lever": LEVER, "armed": False})
