"""Generation optimizations for Evo2: fused Hyena decode, CUDA graphs and speculative decoding."""

import sys

from evo2_opt import is_verbose

PREFIX = "[evo2-opt]"
MEMBERS_OF = {"exact": ("hyenafuse", "cudagraph"), "fast": ("hyenafuse", "cudagraph", "specdec")}


class NotApplicable(RuntimeError):
    """Raised when an optimization is unavailable and should be skipped."""


class GenerationRefused(RuntimeError):
    """Raised when an optimization cannot run with this model or environment."""


def arm_members(model, members, log, local_path=None) -> dict:
    from evo2_opt.gen import hyenafuse, cudagraph

    out = {}
    for name in members:
        try:
            if name == "hyenafuse":
                from evo2_opt.kit import sums

                if not sums.as_expected():
                    raise NotApplicable("the custom kernel cannot match this PyTorch version's summation order")
                hyenafuse.arm(model, selftest=False)
            elif name == "cudagraph":
                cudagraph.install(model)
            elif name == "specdec":
                from evo2_opt.gen import specdec

                specdec.install(model, local_path=local_path, log=log)
            else:
                raise GenerationRefused(f"unknown generation optimization {name!r}")
            out[name] = "armed"
        except NotApplicable as e:
            out[name] = f"n/a: {e}"
        except (hyenafuse.HyenaFuseRefused, cudagraph.CaptureRefused) as e:
            raise GenerationRefused(f"{name}: {e}") from e
    return out


def arm(evo2_model, log=None, mode="exact", local_path=None) -> dict:
    """Enable the mode's optimizations on the model and return their status."""
    from evo2_opt.gen import cudagraph

    log = log or sys.stderr
    out = arm_members(evo2_model, MEMBERS_OF[mode], log, local_path=local_path)
    words = "; ".join(f"{k}={v}" for k, v in out.items())
    tail = (
        " - generate() uses a fused Hyena decode step, replayed from a CUDA graph "
        f"after {cudagraph.WARMUP} warm-up steps per call"
    )
    if mode == "fast":
        from evo2_opt.gen import specdec

        evo2_model.model._evo2_gen_fast = True  # Read by kit/short_prompts.py.
        rec = specdec.status(evo2_model)
        if out.get("specdec") == "armed":
            tail += (
                f"; generation=speculative(draft={specdec.DRAFT_NAME},k={rec.get('k', specdec.K)}): each round drafts "
                f"k tokens with {specdec.DRAFT_NAME} and checks them in one pass. Tokens are sampled from the main "
                "model's distribution, but a given seed produces a different sequence than in the original. Scoring "
                "is the same as in exact mode"
            )
        else:
            tail += (
                "; generation=exact: speculative sampling is off, so tokens and logits match the original for "
                "prompts of six or more bases"
            )
    if is_verbose():
        print(f"{PREFIX} GENERATION {words}{tail}", file=log, flush=True)
    else:
        for name, what in (
            ("hyenafuse", "WARNING: The fused norm and decode step are"),
            ("specdec", "WARNING: Speculative sampling is"),
        ):
            if out.get(name, "armed") != "armed":
                print(f"{PREFIX} {what} off, because {out[name].removeprefix('n/a: ')}.", file=log, flush=True)
    return out
