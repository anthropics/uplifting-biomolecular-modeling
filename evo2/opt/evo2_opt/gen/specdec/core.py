# Restates code from vortex's sample.py and Evo 2's models.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): the sampler returns its
# probabilities, for speculative sampling.
"""Speculative sampling for Evo 2 using multi-token cached calls and state rollback.

Cached Hyena layers are hooked to run their single-step update once per position. Rollback restores
snapshots of the recurrent state and lowers `seqlen_offset` for attention. The sampler follows
vortex/model/sample.py:30-59.
"""

import contextlib
from evo2_opt._interrupts import from_signal_handler
from evo2_opt._oom import is_oom
import time

TAG = "[evo2-gen specdec]"


def _is_hyena(sh, idx):
    return sh.block_idx_to_name(idx) != "mha"


def _make_filter_forward(stock_bound, filt, sh):
    import torch

    def forward(u, inference_params=None, padding_mask=None, *args, **kwargs):
        if (
            inference_params is not None
            and padding_mask is None
            and torch.is_tensor(u)
            and u.dim() == 3
            and u.shape[1] > 1
            and filt.layer_idx in inference_params.fir_state_dict
        ):
            stack = sh.__dict__.get("_evo2_gen_specdec_stack")
            ys = []
            for i in range(u.shape[1]):
                y, inference_params = stock_bound(u[:, i : i + 1], inference_params, None)
                ys.append(y)
                if stack is not None and stack.recording:
                    stack.record_layer(filt.layer_idx, i + 1)
            return torch.cat(ys, dim=1), inference_params
        out = stock_bound(u, inference_params, padding_mask, *args, **kwargs)
        stack = sh.__dict__.get("_evo2_gen_specdec_stack")
        if (
            stack is not None
            and stack.recording
            and inference_params is not None
            and torch.is_tensor(u)
            and u.dim() == 3
            and u.shape[1] == 1
            and filt.layer_idx in inference_params.fir_state_dict
        ):
            stack.record_layer(filt.layer_idx, stack.single_step_entry)
        return out

    forward._evo2_gen_specdec = True
    return forward


def install_hooks(sh):
    """Hook each HyenaCascade of `sh` for multi-token cached calls. Idempotent.

    Returns the number of layers hooked.
    """
    n = 0
    for idx, blk in enumerate(sh.blocks):
        if not _is_hyena(sh, idx):
            continue
        filt = blk.filter
        cur = filt.__dict__.get("forward")
        if cur is not None:
            if getattr(cur, "_evo2_gen_specdec", False):
                continue
            raise RuntimeError(
                f"{TAG} Cannot enable speculative sampling, because the filter of block {idx} already has a "
                f"custom forward ({cur!r})"
            )
        filt.forward = _make_filter_forward(
            lambda *args, _filt=filt, **kwargs: type(_filt).forward(_filt, *args, **kwargs), filt, sh
        )
        n += 1
    return n


def remove_hooks(sh):
    n = 0
    for idx, blk in enumerate(sh.blocks):
        if not _is_hyena(sh, idx):
            continue
        cur = blk.filter.__dict__.get("forward")
        if cur is not None and getattr(cur, "_evo2_gen_specdec", False):
            del blk.filter.__dict__["forward"]
            n += 1
    sh.__dict__.pop("_evo2_gen_specdec_stack", None)
    return n


class StateStack:
    """Snapshots of a StripedHyena's recurrent state, with `depth + 1` entries.

    Each slot refers to one live state tensor.
    """

    def __init__(self, sh, ipd, depth):
        self.sh = sh
        self.depth = int(depth)
        self.slots = []
        self.layer_slots = {}
        for idx, blk in enumerate(sh.blocks):
            name = sh.block_idx_to_name(idx)
            if name == "mha":
                continue
            params = ipd[name]
            filt = blk.filter
            mine = [(params.fir_state_dict, idx)]
            if filt.fir_inner_filter_length is not None:
                mine.append((params.fir_inner_state_dict, idx))
            else:
                mine.append((params.state_dict, idx))
            self.layer_slots[idx] = list(range(len(self.slots), len(self.slots) + len(mine)))
            self.slots += mine
        self.entries = [[None] * len(self.slots) for _ in range(self.depth + 1)]
        self.recording = False
        self.single_step_entry = 0
        self.flat = None
        self.flat_entries = None
        self.events = {
            "realloc": 0,
            "rebind_restore": 0,
            "records": 0,
            "commits": 0,
            "snapshots": 0,
            "flatten": 0,
            "flat_fallbacks": 0,
        }

    def flatten(self):
        """Rebind all slots to views of one flat buffer per (device, dtype).

        Call after the first cached step and before any CUDA graph capture.
        """
        import torch

        groups = {}
        for si, (d, k) in enumerate(self.slots):
            t = d[k]
            groups.setdefault((t.device, t.dtype), []).append(si)
        self.flat = []
        for (dev, dt), sis in groups.items():
            n = sum(self.slots[si][0][self.slots[si][1]].numel() for si in sis)
            buf = torch.empty(n, device=dev, dtype=dt)
            views, off = [], 0
            for si in sis:
                d, k = self.slots[si]
                t = d[k]
                v = buf[off : off + t.numel()].view(t.shape)
                v.copy_(t)
                d[k] = v
                views.append(v)
                off += t.numel()
            self.flat.append((buf, sis, views))
        self.flat_entries = [[None] * len(self.flat) for _ in range(self.depth + 1)]
        self.events["flatten"] += 1

    def _flat_intact(self):
        return self.flat is not None and all(
            self.slots[si][0][self.slots[si][1]] is v for buf, sis, views in self.flat for si, v in zip(sis, views)
        )

    def _save(self, e, si):
        d, k = self.slots[si]
        t = d[k]
        buf = self.entries[e][si]
        if buf is None or buf.shape != t.shape or buf.dtype != t.dtype or buf.device != t.device:
            if buf is not None:
                self.events["realloc"] += 1
            buf = t.detach().clone()
            self.entries[e][si] = buf
        else:
            buf.copy_(t)

    def snapshot(self, e=0):
        """Copy all state slots into entry `e`."""
        if self.flat is not None:
            if self._flat_intact():
                for gi, (buf, sis, views) in enumerate(self.flat):
                    fe = self.flat_entries[e][gi]
                    if fe is None:
                        self.flat_entries[e][gi] = buf.clone()
                    else:
                        fe.copy_(buf)
                self.events["snapshots"] += 1
                return
            # Split earlier flat snapshots by slot so they can still be restored.
            for entry, flats in zip(self.entries, self.flat_entries):
                for fe, (_, sis, views) in zip(flats, self.flat):
                    for si, view, part in zip(sis, views, () if fe is None else fe.split([v.numel() for v in views])):
                        entry[si] = part.view_as(view)
            self.flat, self.flat_entries = None, None  # The slots were rebound, so fall back to per-slot copies.
            self.events["flat_fallbacks"] += 1
        for si in range(len(self.slots)):
            self._save(e, si)
        self.events["snapshots"] += 1

    def record_layer(self, layer_idx, e):
        if e > self.depth:
            raise RuntimeError(f"{TAG} Cannot save state {e}, because only {self.depth} states can be saved")
        for si in self.layer_slots[layer_idx]:
            self._save(e, si)
        self.events["records"] += 1

    def commit(self, e):
        """Restore snapshot `e`, copying in place when possible so captured CUDA graphs stay valid."""
        if self.flat is not None and self._flat_intact() and all(fe is not None for fe in self.flat_entries[e]):
            for gi, (buf, sis, views) in enumerate(self.flat):
                buf.copy_(self.flat_entries[e][gi])
            self.events["commits"] += 1
            return
        for si, (d, k) in enumerate(self.slots):
            buf = self.entries[e][si]
            if buf is None:
                raise RuntimeError(f"{TAG} Cannot restore state {e}, because slot {si} (layer {k}) was never saved")
            cur = d[k]
            if cur.shape == buf.shape and cur.dtype == buf.dtype and cur.device == buf.device:
                cur.copy_(buf)
            else:
                d[k] = buf.clone()
                self.events["rebind_restore"] += 1
        self.events["commits"] += 1

    @contextlib.contextmanager
    def record(self, single_step_entry=0):
        self.recording, self.single_step_entry = True, single_step_entry
        try:
            yield self
        finally:
            self.recording = False

    def nbytes(self):
        n = sum(b.numel() * b.element_size() for row in self.entries for b in row if b is not None)
        if self.flat_entries:
            n += sum(fe.numel() * fe.element_size() for row in self.flat_entries for fe in row if fe is not None)
        return n


def set_offsets(ipd, off):
    for name in ("mha", "hcl", "hcm", "hcs"):
        p = ipd.get(name)
        if p is not None:
            p.seqlen_offset = int(off)


def transformed_probs(logits, top_k, top_p, temperature):
    """Return the float32 [B, V] distribution that vortex's sampler draws from.

    Mirrors `vortex.model.sample.sample(logits, top_k, top_p, temperature)`, including its use of
    the logits' own dtype.
    """
    import torch
    from vortex.model.sample import modify_logits_for_top_p_filtering

    logits = torch.nan_to_num(logits)
    logits = torch.where(logits == float("-inf"), 0, logits)
    logits = torch.where(logits == float("inf"), 0, logits)
    V = logits.shape[-1]
    if top_k == 1:
        idx = logits.argmax(dim=-1, keepdim=True)
        return torch.zeros(logits.shape, dtype=torch.float32, device=logits.device).scatter_(-1, idx, 1.0)
    if top_k > 0:
        kk = min(top_k, V)
        logits_top, indices = torch.topk(logits, kk, dim=-1)
        if temperature != 1.0:
            logits_top /= temperature
        modify_logits_for_top_p_filtering(logits_top, top_p)
        pk = torch.softmax(logits_top, dim=-1)
        probs = torch.zeros(logits.shape, dtype=pk.dtype, device=logits.device).scatter_(-1, indices, pk)
    else:
        logits_top = logits / temperature if temperature != 1.0 else logits.clone()
        modify_logits_for_top_p_filtering(logits_top, top_p)
        probs = torch.softmax(logits_top, dim=-1)
    probs = probs.float()
    return probs / probs.sum(-1, keepdim=True)


@contextlib.contextmanager
def single_device_construction(device_index=0):
    """Make `torch.cuda.device_count()` return 1 so vortex builds the model on cuda:0 only."""
    import torch

    if device_index != 0:
        raise ValueError(f"{TAG} single_device_construction only supports cuda:0")
    real = torch.cuda.device_count
    torch.cuda.device_count = lambda: 1
    try:
        yield
    finally:
        torch.cuda.device_count = real


def load_draft(model_name, local_path):
    """Load the draft model with the upstream constructor on cuda:0."""
    from evo2 import Evo2
    from evo2_opt import activation

    with single_device_construction(0), activation.plain_construction():
        return Evo2(model_name, local_path=local_path)


def _striped(model):
    return getattr(model, "model", model)


class Refused(ValueError):
    """Raised for a call the speculative loop does not handle.

    The caller should run it with upstream generation instead.
    """


def generate(
    target,
    draft,
    prompt_seqs,
    *,
    k,
    n_tokens=500,
    temperature=1.0,
    top_k=4,
    top_p=1.0,
    batched=True,
    cached_generation=True,
    verbose=1,
    force_prompt_threshold=None,
    tokenizer=None,
    slide_keep=4096,
    progress=None,
):
    """Run speculative sampling, with `draft` proposing `k` tokens per round for `target`.

    Takes the keywords of `Evo2.generate`, as in evo2/models.py:146. Prompts run one at a time at
    batch 1. Returns a `GenerationOutput` with per-prompt statistics in `.speculative`.
    """
    import torch
    from vortex.model.generation import GenerationOutput

    if not cached_generation:
        raise Refused("cached_generation=False is not supported")
    if force_prompt_threshold is not None:
        raise Refused(f"force_prompt_threshold={force_prompt_threshold} is not supported")
    if n_tokens < 1 or any(len(prompt) + n_tokens <= k + 2 for prompt in prompt_seqs):
        raise Refused("too few tokens to use the draft model")
    tsh, dsh = _striped(target), _striped(draft)
    tok = tokenizer or getattr(target, "tokenizer", None)
    if tok is None:
        from vortex.model.tokenizer import CharLevelTokenizer

        tok = CharLevelTokenizer(512)
    seqs, logits_out, lp_means, records = [], [], [], []
    for i, prompt in enumerate(prompt_seqs):
        if progress is not None:
            progress.update(prompt=i, emitted=0, rounds=0)
        r = _generate_one(
            tsh,
            dsh,
            tok,
            prompt,
            n_tokens=int(n_tokens),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            k=int(k),
            slide_keep=int(slide_keep),
            progress=progress,
        )
        seqs.append(r["sequence"])
        logits_out.append(r["logits"])
        lp_means.append(r["logprobs_mean"])
        records.append(r["record"])
        if verbose:
            print(f'Prompt: "{prompt}",\tOutput: "{r["sequence"]}",\tScore: {r["logprobs_mean"]}')
    if batched and len(set(map(len, prompt_seqs))) == 1:
        logits_out = [torch.cat(logits_out)]
    out = GenerationOutput(sequences=seqs, logits=logits_out, logprobs_mean=lp_means)
    out.speculative = records
    return out


def _generate_one(
    tsh, dsh, tok, prompt, *, n_tokens, temperature, top_k, top_p, k, slide_keep=4096, draft_context=None, progress=None
):
    import torch
    from vortex.model.generation import logits_to_logprobs
    from . import rule as R

    t_start = time.perf_counter()
    dev_t = torch.device(tsh.block_idx_to_device[0])
    dev_d = torch.device(dsh.block_idx_to_device[0])
    ids = list(tok.tokenize(prompt))
    L = len(ids)
    dmax = int(dsh.config.get("max_seqlen", 8192))
    if draft_context is not None:
        dmax = min(dmax, int(draft_context))
    if slide_keep < 8 * (k + 2) or dmax < 16 * (k + 2):
        raise Refused(f"slide_keep ({slide_keep}) or the draft model's context ({dmax}) is too small for k={k}")
    greedy = top_k == 1
    x = torch.tensor(ids, dtype=torch.long, device=dev_t)[None]
    tot = L + n_tokens
    ipd_t = tsh.initialize_inference_params(max_seqlen=tot)
    ipd_t["mha"].max_batch_size = 1
    d_tot = min(tot, dmax)
    ipd_d = dsh.initialize_inference_params(max_seqlen=d_tot)
    ipd_d["mha"].max_batch_size = 1
    d_base = 0
    bg = tsh.__dict__.get("_evo2_gen_specdec_targetgraph")
    if bg is not None:
        bg.set_width(k + 1)
    tstack = StateStack(tsh, ipd_t, depth=k + 1)
    dstack = StateStack(dsh, ipd_d, depth=k + 1)
    tsh._evo2_gen_specdec_stack = tstack
    dsh._evo2_gen_specdec_stack = dstack
    rounds = []
    events = {
        "k_shrunk_at_end": 0,
        "residual_zero_mass": 0,
        "draft_slides": 0,
        "draft_slide_positions": [],
        "draft_stack_unflattened": 0,
    }
    t_draft = t_target = 0.0
    try:
        with torch.inference_mode():
            # Prefill both models. The draft gets only the prompt's tail if its cache is too small.
            logits_t, _ = tsh(x, inference_params_dict=ipd_t)
            if L > d_tot - (k + 2):
                d_base = L - min(slide_keep, d_tot - (k + 2))
                events["draft_slides"] += 1
                events["draft_slide_positions"].append(L)
            _ = dsh(x[:, d_base:].to(dev_d), inference_params_dict=ipd_d)
            V = logits_t.shape[-1]
            last = logits_t[:, -1]
            p0 = transformed_probs(last, top_k, top_p, temperature)
            head = int(p0.argmax(-1)) if greedy else R.draw(p0[0])
            out_tokens = [head]
            out_logits = [last[0].float()]
            torch.cuda.synchronize(dev_t)
            t_prefill = time.perf_counter()
            m = L
            set_offsets(ipd_t, L)
            set_offsets(ipd_d, L - d_base)
            d_consumed = L
            n_round = 0
            tested_tot = acc_tot = prop_tot = 0
            alpha_sum = 0.0
            while len(out_tokens) < n_tokens:
                n_round += 1
                # Draft fewer tokens near the end to avoid overflowing the KV cache.
                k_eff = min(k, n_tokens - len(out_tokens))
                if k_eff < k:
                    events["k_shrunk_at_end"] += 1
                seq_now = ids + out_tokens
                t0 = time.perf_counter()
                # Re-prefill the draft on recent tokens when this round would overflow its cache.
                if (m + k_eff) - d_base > d_tot - 1:
                    keep = min(slide_keep, m, d_tot - (k + 2))
                    d_base = m - keep
                    for name in ("mha", "hcl", "hcm", "hcs"):
                        pp = ipd_d[name]
                        for attr in ("fir_state_dict", "fir_inner_state_dict", "state_dict"):
                            if hasattr(pp, attr):
                                getattr(pp, attr).clear()
                    set_offsets(ipd_d, 0)
                    dsh(torch.tensor([seq_now[d_base:m]], dtype=torch.long, device=dev_d), inference_params_dict=ipd_d)
                    d_consumed = m
                    dstack.__init__(dsh, ipd_d, depth=k + 1)  # Prefill creates new slot tensors, so rebuild the stack.
                    events["draft_slides"] += 1
                    events["draft_slide_positions"].append(m)
                qs = []
                for pos in range(d_consumed, m):
                    set_offsets(ipd_d, pos - d_base)
                    dsh(torch.tensor([[seq_now[pos]]], dtype=torch.long, device=dev_d), inference_params_dict=ipd_d)
                d_consumed = m
                cur = torch.tensor([[head]], dtype=torch.long, device=dev_d)
                d_toks = []
                for j in range(1, k_eff + 1):
                    set_offsets(ipd_d, m + j - 1 - d_base)
                    ld, _ = dsh(cur, inference_params_dict=ipd_d)
                    if (
                        dstack.flat is None
                        and dstack.events["flat_fallbacks"] == 0
                        and not events["draft_stack_unflattened"]
                    ):
                        try:
                            dstack.flatten()
                        except Exception as exc:
                            if is_oom(exc) or from_signal_handler(exc):
                                raise
                            events["draft_stack_unflattened"] += 1
                    dstack.snapshot(j)  # Snapshot here, not in the hook, since graph replays run no Python.
                    q = transformed_probs(ld[:, -1], top_k, top_p, temperature)
                    nxt = int(q[0].argmax(-1)) if greedy else R.draw(q[0])
                    cur = torch.tensor([[nxt]], dtype=torch.long, device=dev_d)
                    qs.append(q[0].to(dev_t))
                    d_toks.append(nxt)
                d_consumed = m + k_eff
                torch.cuda.synchronize(dev_d)
                t1 = time.perf_counter()
                t_draft += t1 - t0
                set_offsets(ipd_t, m)
                block = torch.tensor([[head] + d_toks], dtype=torch.long, device=dev_t)
                with tstack.record():
                    # Logits `lt` are [1, k_eff+1, V]. Row i scores `d_toks[i]`, and the last row gives the bonus token.
                    lt, _ = tsh(block, inference_params_dict=ipd_t)
                P = transformed_probs(lt[0], top_k, top_p, temperature)
                torch.cuda.synchronize(dev_t)
                t2 = time.perf_counter()
                t_target += t2 - t1
                drafts = block[0, 1:]
                Q = torch.stack(qs) if qs else P[:0]
                if greedy:
                    n_acc = R.greedy_prefix(P[:k_eff], drafts)
                    alphas = [1.0] * k_eff
                else:
                    u = torch.rand(k_eff, dtype=torch.float64, device=dev_t)
                    n_acc = R.accepted_prefix(P[:k_eff], Q, drafts, u)
                    alphas = [R.acceptance_probability(P[i], Q[i]) for i in range(k_eff)]
                if n_acc == k_eff:
                    row = P[k_eff]
                    new = int(row.argmax(-1)) if greedy else R.draw(row)
                    kind = "bonus"
                else:
                    if greedy:
                        new = int(P[n_acc].argmax(-1))
                    else:
                        res, mass = R.residual(P[n_acc], Q[n_acc])
                        if mass <= 0.0:
                            events["residual_zero_mass"] += 1
                        new = R.draw(res)
                    kind = "corrected"
                    tstack.commit(n_acc + 1)  # Roll the target's state back to just after the last accepted token.
                    if n_acc + 1 < k_eff:
                        dstack.commit(n_acc + 1)
                        d_consumed = m + n_acc + 1
                kept = d_toks[:n_acc] + [new]
                for i, t_id in enumerate(kept):
                    if len(out_tokens) >= n_tokens:
                        break
                    out_tokens.append(t_id)
                    out_logits.append(lt[0, i].float())
                n_tested = n_acc + (1 if kind == "corrected" else 0)
                tested_tot += n_tested
                acc_tot += n_acc
                prop_tot += k_eff
                alpha_sum += sum(alphas[:n_tested])
                rounds.append({"r": n_round, "m": m, "k": k_eff, "accepted": n_acc, "tested": n_tested, "extra": kind})
                if progress is not None:
                    progress["emitted"] = len(out_tokens)
                    progress["rounds"] = n_round
                m = m + n_acc + 1
                head = new
            torch.cuda.synchronize(dev_t)
            t_end = time.perf_counter()
    finally:
        tsh.__dict__.pop("_evo2_gen_specdec_stack", None)
        dsh.__dict__.pop("_evo2_gen_specdec_stack", None)
        if bg is not None:
            bg.restore()
    gen_ids = torch.tensor(out_tokens[:n_tokens], dtype=torch.long)
    logits = torch.stack(out_logits[:n_tokens])[None]
    lp = logits_to_logprobs(logits, gen_ids[None].to(logits.device)).float().cpu().numpy()
    n_out = int(gen_ids.numel())
    record = {
        "prompt_len": L,
        "n_tokens": n_out,
        "k": k,
        "greedy": greedy,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "rounds": n_round,
        "target_calls": n_round + 1,
        "proposed": prop_tot,
        "accepted": acc_tot,
        "tested": tested_tot,
        "accepted_per_proposed": acc_tot / max(prop_tot, 1),
        "acceptance_per_test": acc_tot / max(tested_tot, 1),
        "alpha_expected": alpha_sum / max(tested_tot, 1),
        "tokens_per_target_call": (n_out - 1) / max(n_round, 1),
        "wall_s": {
            "total": t_end - t_start,
            "prefill_and_first_token": t_prefill - t_start,
            "decode": t_end - t_prefill,
            "draft": t_draft,
            "target": t_target,
        },
        "decode_tok_s": (n_out - 1) / max(t_end - t_prefill, 1e-9),
        "draft_context": dmax,
        "draft_cache_len": d_tot,
        "events": {**events, "target_stack": dict(tstack.events), "draft_stack": dict(dstack.events)},
        "state_stack_bytes": {"target": tstack.nbytes(), "draft": dstack.nbytes()},
        "slide_keep": slide_keep,
        "target_graph": (None if bg is None else bg.describe()),
        "round_rows": rounds,
    }
    return {
        "sequence": tok.detokenize(gen_ids.tolist()),
        "logits": logits,
        "logprobs_mean": float(lp.mean()),
        "record": record,
        "token_ids": gen_ids.tolist(),
    }
