"""Reuse the target model's CUDA graph runner for speculative decoding.

The runner's `step_tokens` is temporarily set to the number of draft tokens plus one.
"""

TAG = "[evo2-gen specdec]"


class TargetGraph:
    def __init__(self, runner):
        self.runner = runner
        self.prev_step_tokens = int(getattr(runner, "step_tokens", 1))
        self.mode = getattr(runner, "mode", None)

    @property
    def record(self):
        return self.runner.record

    def set_width(self, width):
        self.runner.step_tokens = int(width)

    def restore(self):
        self.runner.step_tokens = self.prev_step_tokens

    def describe(self):
        r = self.runner.record
        return {
            "mode": self.mode,
            "step_tokens_now": self.runner.step_tokens,
            "prev_step_tokens": self.prev_step_tokens,
            **{
                k: r.get(k)
                for k in ("captures", "replays", "eager_decode_steps", "prefills", "refusals", "disabled", "segments")
            },
        }


def adopt(model):
    """Wrap the model's CUDA graph runner, or return None if it has none."""
    sh = getattr(model, "model", model)
    runner = getattr(sh, "_evo2_gen_cudagraph", None)
    if runner is None:
        return None
    if not hasattr(runner, "step_tokens"):
        raise RuntimeError(
            f"{TAG} The main model's CUDA graph runner cannot check draft tokens (step_tokens is missing)"
        )
    return TargetGraph(runner)
