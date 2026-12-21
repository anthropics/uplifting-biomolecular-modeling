#!/usr/bin/env python
# SPDX-License-Identifier: MIT
#
# Derived from ProteinMPNN, Copyright (c) 2022 Justas Dauparas, MIT licence.
# See NOTICE.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-13): batches sampling
# across backbones, and uses CUDA graphs for sampling and scoring.
"""Run ProteinMPNN sampling, batched across backbones.

Aims to match the outputs of a protein_mpnn_run.py invocation (dauparas/ProteinMPNN @ 8907e66). Each
backbone draws from its own generator, set to its offset in upstream's random stream, with
upstream's shapes and dtypes.
"""

import contextlib

try:  # Optional Triton kernel for `--fused_draw`.
    import triton, triton.language as tl
    from triton.language.extra import libdevice as _tl_libdevice

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False


def _pow2(n):
    """Return the smallest power of two >= n."""
    p = 1
    while p < n:
        p *= 2
    return p


if HAVE_TRITON:
    _PH_M0 = tl.constexpr(0xD2511F53)
    _PH_M1 = tl.constexpr(0xCD9E8D57)
    _PH_W0 = tl.constexpr(0x9E3779B9)
    _PH_W1 = tl.constexpr(0xBB67AE85)

    @triton.jit
    def _mulhilo32(a, b):
        p = a.to(tl.uint64) * tl.full(a.shape, b, tl.uint64)
        return (p >> 32).to(tl.uint32), (p & 0xFFFFFFFF).to(tl.uint32)

    @triton.jit
    def _fused_draw_kernel(probs_ptr, out_ptr, seed_ptr, off_ptr, ndraw_ptr, active_ptr, B: tl.constexpr, BP: tl.constexpr, A: tl.constexpr, AP: tl.constexpr, INC: tl.constexpr, F64: tl.constexpr):
        """Sample one decode step, with one program per backbone.

        For backbone b, this repeats PyTorch's ATen computation of `torch.multinomial(p, 1,
        generator=g_b)`:

            p = probs[b*B:(b+1)*B]
            q = empty_like(p).exponential_(1, g_b)
            S_t[b*B:(b+1)*B] = argmax(p / q, -1)

        q's element (r, a) comes from Philox4x32-10 subsequence r*A + a at the generator's (seed,
        offset) — aten's distribution kernel runs one thread per element at these sizes —: in
        float32 the first curand_uniform4 value through -__logf(u), in float64 the first
        curand_uniform2_double value through -log(u), each with torch's 1 - eps/2 clamp; the
        quotient is IEEE division in that dtype; argmax takes the leftmost maximum. In this
        Triton kernel, the float32 division is approximate.

        The generator's offset is off[b] + ndraw[b] * INC, a multiple of 4. INC is the Philox
        increment of one such call. ndraw[b] counts the backbone's draws in this sampling round, on
        active steps only. Inactive backbones are left unchanged, since upstream skips their fully
        masked step. BP and AP are B and A rounded up to powers of two. The padding is masked, so
        any --batch_size works.

        At start-up, `Worker.decide_fused_draw` checks on the device, in the job's dtype, that the
        draws match PyTorch's bitwise.
        """
        b = tl.program_id(0)
        act = tl.load(active_ptr + b)
        seed = tl.load(seed_ptr + b)
        off = tl.load(off_ptr + b) + tl.load(ndraw_ptr + b) * INC
        rows = tl.arange(0, BP)[:, None]
        cols = tl.arange(0, AP)[None, :]
        valid = (cols < A) & (rows < B)
        sub = (rows * A + cols).to(tl.uint32)  # curand subsequence = the element's index in the [B, A] tensor
        q4 = off // 4
        c0 = tl.full([BP, AP], 0, tl.uint32) + (q4 & 0xFFFFFFFF).to(tl.uint32)
        c1 = tl.full([BP, AP], 0, tl.uint32) + ((q4 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        c2 = sub
        c3 = tl.zeros([BP, AP], tl.uint32)
        k0 = tl.full([BP, AP], 0, tl.uint32) + (seed & 0xFFFFFFFF).to(tl.uint32)
        k1 = tl.full([BP, AP], 0, tl.uint32) + ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
        for _ in range(10):  # Philox4x32-10 (curand's rounds and key schedule)
            hi0, lo0 = _mulhilo32(c0, _PH_M0)
            hi1, lo1 = _mulhilo32(c2, _PH_M1)
            n0 = hi1 ^ c1 ^ k0
            n1 = lo1
            n2 = hi0 ^ c3 ^ k1
            n3 = lo0
            c0, c1, c2, c3 = n0, n1, n2, n3
            k0 = k0 + tl.full([BP, AP], _PH_W0, tl.uint32)
            k1 = k1 + tl.full([BP, AP], _PH_W1, tl.uint32)
        if F64:
            zz = c0.to(tl.uint64) ^ (c1.to(tl.uint64) << 21)  # curand's _curand_uniform_double_hq(x, y): (0, 1]
            u = zz.to(tl.float64) * 1.1102230246251565e-16 + (1.1102230246251565e-16 / 2.0)
            eps64: tl.constexpr = 2.220446049250313e-16
            # aten's exponential transformation, double: log
            lg = tl.where(u >= 1.0 - eps64 / 2, -eps64 / 2, _tl_libdevice.log(u))
            q = -1.0 * lg
        else:
            # curand's _curand_uniform: (0, 1]
            u32 = c0.to(tl.float32) * 2.3283064365386963e-10 + (2.3283064365386963e-10 / 2.0)
            eps32: tl.constexpr = 1.1920928955078125e-07
            # aten's exponential transformation, float: __logf
            lg32 = tl.where(u32 >= 1.0 - eps32 / 2, -eps32 / 2, _tl_libdevice.fast_logf(u32))
            q = -1.0 * lg32
        pr = tl.load(probs_ptr + (b * B + rows) * A + cols, mask=valid, other=0.0)
        w = tl.where(valid, pr / q, -1.0)
        idx = tl.argmax(w, axis=1)
        tl.store(out_ptr + b * B + tl.arange(0, BP), idx.to(tl.int64), mask=(tl.arange(0, BP) < B) & (act != 0))
        tl.store(ndraw_ptr + b, tl.load(ndraw_ptr + b) + (act != 0).to(tl.int64))


import sys, os, json, time, copy, argparse, hashlib, subprocess, re, types
import numpy as np, torch, torch.nn.functional as F

MPNN_DIR = os.environ.get("MPNN_DIR", "/opt/ProteinMPNN")
# Exact mode sets MPNN_UTILS_DIR to the bundled upstream source.
sys.path.insert(0, os.environ.get("MPNN_UTILS_DIR", MPNN_DIR))
from protein_mpnn_utils import (
    tied_featurize,
    ProteinMPNN,
    StructureDatasetPDB,
    _scores,
    _S_to_seq,
    gather_nodes,
    cat_neighbors_nodes,
)

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
BASE_CPU_STATE = None


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def torch_is_changed():
    nn = torch.nn
    if torch.is_autocast_enabled():
        return True
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        return True
    forwards = {
        name + ".forward": getattr(nn, name).forward for name in ("Linear", "GELU", "LayerNorm", "Dropout", "Embedding")
    }
    functions = (
        torch.manual_seed, torch.multinomial, torch.randn, torch.randn_like, F.linear, F.gelu, F.layer_norm, F.dropout,
        F.embedding, *forwards.values(),
    )
    from_torch = all(
        type(f) is types.BuiltinFunctionType or getattr(f, "__globals__", {}).get("__name__", "").startswith("torch.")
        for f in functions
    )
    return not (from_torch and all(f.__qualname__ == name for name, f in forwards.items()))


def load_model(weights, device):
    ck = torch.load(weights, map_location=device)
    load_model.last_sha = hashlib.sha256(open(weights, "rb").read()).hexdigest()
    model = ProteinMPNN(
        ca_only=False,
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        augment_eps=0.0,
        k_neighbors=ck["num_edges"],
    )
    model.to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


# Upstream's jsonl dictionaries, loaded in main() and passed to tied_featurize.
FIXED_POSITIONS_DICT = None
OMIT_AA_DICT = None
BIAS_BY_RES_DICT = None
PSSM_DICT = None


def load_jsonl_dict(path, merge=False, option=None):
    """Load a jsonl dictionary as protein_mpnn_run.py does.

    Returns None if the path is not a file, else the last line's object, or all lines merged if `merge`.
    """
    if not (path and os.path.isfile(path)):
        if path:
            print(
                "inputs: %s is NOT loaded because %s is not a file. Continuing without it" % (option or "jsonl", path),
                flush=True,
            )
        return None
    with open(path) as fh:
        json_list = list(fh)
    if merge:
        d = {}
        for json_str in json_list:
            d.update(json.loads(json_str))
        return d
    if not json_list:  # Upstream fails here too.
        sys.exit(
            "inputs: nothing designed: %s (--%s) is empty. Add a dictionary to it, or leave the option out"
            % (path, option)
        )
    for json_str in json_list:
        d = json.loads(json_str)
    return d


def native_header_due(T, j, T0):
    """Return whether upstream writes the native sequence's FASTA record in this round.

    Listing the first temperature twice writes the record twice.
    """
    return j == 0 and T == T0


def featurize_one(protein, device, chain_id_dict):
    """Featurize one copy of the protein with upstream's tied_featurize."""
    try:
        return tied_featurize(
            [protein], device, chain_id_dict, FIXED_POSITIONS_DICT, OMIT_AA_DICT, None, PSSM_DICT, BIAS_BY_RES_DICT,
            ca_only=False,
        )
    except (LookupError, ValueError) as e:
        raise ValueError(
            "can't use backbone %s. It may be empty, lack a chain or position that you specified, or have no entry "
            "in one of your .jsonl files" % protein["name"]
        ) from e


def make_gen(device, seed, offset=None, B=8):
    """Return a generator positioned at `offset` in the seeded stream.

    On CPU, `offset` lists the preceding backbones' draws to replay.
    """
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    if device.type != "cuda" and BASE_CPU_STATE is not None:
        g.set_state(BASE_CPU_STATE)  # Like upstream, start from the CPU RNG state left by model initialization.
    if offset is None:
        return g
    if isinstance(offset, int):
        g.set_offset(offset)
    else:
        p = torch.full((B, 21), 1.0 / 21, device=device, dtype=torch.float64)
        for L, n_draws in offset:
            torch.randn((B, L), device=device, generator=g)
            for n_draw in n_draws:
                torch.randn((B, L), device=device, generator=g)
                for _ in range(n_draw):
                    torch.multinomial(p, 1, generator=g)
    return g


def probe_consumption(device, L, n_draws, B=8):
    g = make_gen(device, 0)
    torch.randn((B, L), device=device, generator=g)
    p = torch.full((B, 21), 1.0 / 21, device=device, dtype=torch.float32)
    for n_draw in n_draws:
        torch.randn((B, L), device=device, generator=g)
        for _ in range(n_draw):
            torch.multinomial(p, 1, generator=g)
    return int(g.get_offset())


def decoding_order_mask(decoding_order, E_idx):
    """Return upstream's mask of the neighbors decoded before each residue."""
    device = E_idx.device
    mask_size = E_idx.shape[1]
    permutation_matrix_reverse = F.one_hot(decoding_order, num_classes=mask_size).float()
    order_mask_backward = torch.einsum("ij, biq, bjp->bqp", (1-torch.triu(torch.ones(mask_size, mask_size, device=device))), permutation_matrix_reverse, permutation_matrix_reverse)
    return torch.gather(order_mask_backward, 2, E_idx).unsqueeze(-1)


def fmt4(x):
    return np.format_float_positional(np.float32(x), unique=False, precision=4)


# Row ceiling for --hybrid_gemm groups, by compute capability. The batched message GEMM of a decode
# batch runs over groups of backbones whose row count g*B stays at or below the card's ceiling, so
# that cuBLAS serves the group from the kernel family it uses for the stock per-backbone shape (M =
# B*Kn rows) and the two accumulate identically. Measured with torch 2.5.1+cu124 (cuBLAS 12.4),
# fp32, Kn = 48, B = 8: on sm_80 (A100-SXM4-80GB) groups of up to 112 rows (M <= 5376:
# ampere_sgemm_32x32 / 64x32_sliced1x4) are bit-identical to the stock shape and 120 rows and more
# (M >= 5760: ampere_sgemm_32x128) differ by ~1e-6, so a 16-backbone batch runs as two groups of 8;
# on sm_90 (H100, H200) every group up to the 16-backbone batch (M = 6144) is bit-identical, so no
# ceiling applies.
#
# A GPU not in the table has no ceiling. Before any output, Worker.decide_hybrid still checks every
# (B, g, Kn) shape a job uses. The ceiling only chooses g so that this check can pass. If an entry
# is wrong for an environment, the check fails and the job runs without the optimization, so results
# stay exact.
HYBRID_GROUP_ROWS = {(8, 0): 112}


def plan_batches(order, lengths, bb_batch, kmin):
    """Split `order` into batches of at most `bb_batch` backbones.

    A backbone shorter than `kmin` runs alone with upstream's shapes.
    """
    if bb_batch <= 1 or all(lengths[i] >= kmin for i in order):
        return [list(order[i : i + bb_batch]) for i in range(0, len(order), bb_batch)]
    batches, cur = [], []
    for i in order:
        if lengths[i] < kmin:
            if cur:
                batches.append(cur)
                cur = []
            batches.append([i])
        else:
            cur.append(i)
            if len(cur) == bb_batch:
                batches.append(cur)
                cur = []
    if cur:
        batches.append(cur)
    return batches


def hybrid_groups(K, B, ceiling):
    """Return the backbone group sizes for the batched message GEMM.

    The result is [K] if the GPU has no row limit or K*B rows fit within it. Otherwise, K is split
    into the fewest near-equal groups of at most max(1, ceiling // B) backbones, largest first.
    """
    if not ceiling or K * B <= ceiling:
        return [K]
    n = -(-K // max(1, ceiling // B))
    base, extra = divmod(K, n)
    return [base + 1] * extra + [base] * (n - extra)


class Worker:
    def __init__(self, model, device, temperature, seed, chunk_gemm=False, cache_enc_ctx=False, graph_rng=False):
        self.model, self.device, self.T, self.seed = model, device, temperature, seed
        self.rounds = [(temperature, 0)]
        self.pssm_multi, self.pssm_threshold, self.pssm_log_odds_flag, self.pssm_bias_flag = 0.0, 0.0, False, False
        self.cache_enc_ctx, self.graph_rng = cache_enc_ctx, graph_rng
        self.save_score = self.save_probs = False
        self.graph_stats = {"captures": 0, "capture_s": 0.0, "replays": 0}
        # Run the per-step decoder GEMMs with upstream's per-backbone row count, so cuBLAS picks the
        # same kernel and probabilities match bitwise.
        self.chunk_gemm = chunk_gemm
        self.omit_AAs_np = np.array([AA in getattr(Worker, "OMIT_AAS", "X") for AA in ALPHABET]).astype(np.float32)
        # Keep float64, since upstream builds bias_AAs_np in float64.
        self.bias_AAs_np = np.array(getattr(Worker, "BIAS_AAS_NP", np.zeros(len(ALPHABET))))
        self.constant = torch.tensor(self.omit_AAs_np, device=device)
        self.constant_bias = torch.tensor(self.bias_AAs_np, device=device)
        self.stream_offset = 0
        self.consumption_cache = {}
        try:
            self.commit = "unknown" if re.search(r"""[\s'"$`\\;&|<>()]""", MPNN_DIR) else subprocess.check_output(["git", "--git-dir", f"{MPNN_DIR}/.git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()   # Run upstream's `git --git-dir MPNN_DIR/.git rev-parse HEAD` without a shell. Paths with these characters give "unknown", as in upstream.
        except Exception:
            self.commit = "unknown"
        self.weights_sha = getattr(load_model, "last_sha", "unknown")
        self.timers = {
            "featurize": 0.0,
            "encoder_fwd": 0.0,
            "sample": 0.0,
            "rescore": 0.0,
            "d2h_write": 0.0,
            "rng_setup": 0.0,
        }
        self._gens = {}
        self._fwd_slots, self._fwd_pools = {}, {}
        # --fused_draw (main() sets it; decide_fused_draw probes it and measures the Philox increment of one draw)
        self.fused_draw = False
        self.draw_inc = None
        self.feats = {}
        # Number of batches decoded concurrently, each on its own CUDA stream.
        self.lanes = self.DECODE_LANES if device.type == "cuda" else 1
        self._slots = [None] * self.lanes
        self._lane = 0
        if device.type == "cuda":
            lo, hi = torch.cuda.Stream.priority_range()
            self.sN, self.sR = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
            self.sD = [torch.cuda.Stream(device=device, priority=hi) for _ in range(self.lanes)]
            # torch keeps one cuBLAS workspace per stream, so graphs that replay concurrently or are
            # freed separately must be captured on different streams.
            self.sC = [torch.cuda.Stream(device=device) for _ in range(self.lanes)]
            # Stay within torch's pool of 32 streams per priority, or graphs may share cuBLAS workspaces.
            self._fwd_streams = [
                torch.cuda.Stream(device=device) if torch.__version__ >= "2.6" else None
                for _ in range(2 * self.FWD_GRAPHS_KEPT)
            ]
        else:
            self.sN = self.sR = None
            self.sD = self.sC = [None]

    DECODE_LANES = 3
    DECODE_CHUNK = 16

    def gen_for(self, lane, b, offset, B):
        """Return the generator for (lane, b), reseeded and set to `offset`.

        On CUDA the object is reused because captured graphs may reference it.
        """
        if self.device.type != "cuda":
            return make_gen(self.device, self.seed, offset, B)
        g = self._gens.get((lane, b))
        if g is None:
            g = self._gens[(lane, b)] = torch.Generator(device=self.device)
        g.manual_seed(self.seed); g.set_offset(offset)
        return g

    def _enter(self, c):
        self._cur_Ls = list(c["Ls"])
        self._batch_serial = c["serial"]
        self._enc_cache_key, self._enc_cache_val = c.get("enc_key"), c.get("enc")

    def _stream(self, st):
        return torch.cuda.stream(st) if st is not None else contextlib.nullcontext()

    def _event(self, st):
        if st is None:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(st)
        return ev

    def n_draw_stock(self, f, B, p=None, gen=None):
        """Count the multinomial calls upstream's sample() makes for this protein.

        If residues are missing, `gen` must be positioned at the start of the sampling round.
        """
        X, mask, chain_M, chain_M_pos = f[0], f[2], f[4], f[10]
        L = int(X.shape[1])
        if bool((mask[0] != 0).all()):
            return L
        assert gen is not None, "n_draw_stock: gapped backbone needs the positioned generator"
        randn_2 = torch.randn((B, L), device=X.device, generator=gen)
        chain_mask = (chain_M * chain_M_pos * mask)[0:1].expand(B, L)
        decoding_order = torch.argsort((chain_mask + 0.0001) * (torch.abs(randn_2)))
        mg = torch.gather(mask[0:1].expand(B, L), 1, decoding_order)
        return int((~(mg == 0).all(dim=0)).sum().item())

    def inc_mult(self, B=8):
        """Measure the Philox offset increment of one CUDA torch.multinomial call, once per B.

        See CUDAGeneratorImpl::philox_cuda_state in PyTorch.
        """
        if not hasattr(self, "_inc_mult"):
            self._inc_mult, self._inc_randn = {}, {}
        if B not in self._inc_mult:
            g = make_gen(self.device, 0)
            p = torch.full((B, 21), 1.0 / 21, device=self.device, dtype=torch.float32)
            torch.multinomial(p, 1, generator=g)
            self._inc_mult[B] = int(g.get_offset())
        return self._inc_mult[B]

    def inc_randn(self, L, B=8):
        """Measure the Philox offset increment of one randn((B, L)) call."""
        self.inc_mult(B)
        if (B, L) not in self._inc_randn:
            g = make_gen(self.device, 0)
            torch.randn((B, L), device=self.device, generator=g)
            self._inc_randn[(B, L)] = int(g.get_offset())
        return self._inc_randn[(B, L)]

    def n_draws_stock(self, f, B, gen, n_rounds):
        """Count each round's multinomial calls for a protein with missing residues, advancing `gen`."""
        out = []
        for _ in range(n_rounds):
            n_draw = self.n_draw_stock(f, B, gen=gen)
            out.append(n_draw)
            if self.device.type == "cuda":
                gen.set_offset(int(gen.get_offset()) + n_draw * self.inc_mult(B))
            else:
                p = torch.full((B, 21), 1.0 / 21, device=self.device, dtype=torch.float64)
                for _ in range(n_draw):
                    torch.multinomial(p, 1, generator=gen)
        return out

    def consumption(self, L, n_draws, B=8):
        """Return the Philox offset consumed by one protein in upstream's run."""
        key = (B, L, tuple(n_draws))
        if key not in self.consumption_cache:
            if getattr(self, "analytic_offsets", False) and self.device.type == "cuda":
                # Sum the measured per-call offset increments instead of replaying every draw.
                self.consumption_cache[key] = (1 + len(n_draws)) * self.inc_randn(L, B) + sum(n_draws) * self.inc_mult(
                    B
                )
            else:
                self.consumption_cache[key] = probe_consumption(self.device, L, list(n_draws), B)
        return self.consumption_cache[key]

    # A batch of K backbones goes through the stages (upstream's code, unchanged) in this order:
    # prep and native once, decode and rescore for each round, then finalize.
    def prep(self, proteins, chain_id_dict, B=8, lane=0):
        """Featurize a batch, position its generators and draw randn_1."""
        dev = self.device
        K = len(proteins)
        N = K * B
        self._serial = getattr(self, "_serial", 0) + 1
        c = {"proteins": proteins, "K": K, "N": N, "B": B, "serial": self._serial, "lane": lane}
        with self._stream(self.sN):
            t0 = time.time()
            feats = [
                self.feats.pop(p["name"]) if p["name"] in self.feats else featurize_one(p, dev, chain_id_dict)
                for p in proteins
            ]
            Ls = [int(f[0].shape[1]) for f in feats]
            Lmax = max(Ls)

            def pad_rep(x, fill=0.0):
                # Pad [1, L, ...] to Lmax with `fill`, then expand to [B, Lmax, ...].
                if x.dim() == 1:
                    return x
                padn = Lmax - x.shape[1]
                if padn:
                    shape = list(x.shape)
                    shape[1] = padn
                    x = torch.cat([x, torch.full(shape, fill, dtype=x.dtype, device=x.device)], 1)
                return x.expand(B, *x.shape[1:]).contiguous()

            cols = {}
            names = [
                "X", "S", "mask", "lengths", "chain_M", "chain_encoding_all", "chain_list_list", "visible_list_list",
                "masked_list_list", "masked_chain_length_list_list", "chain_M_pos", "omit_AA_mask", "residue_idx",
                "dihedral_mask", "tied_pos_list_of_lists_list", "pssm_coef", "pssm_bias", "pssm_log_odds_all",
                "bias_by_res_all", "tied_beta",
            ]
            tens = [
                "X", "S", "mask", "chain_M", "chain_encoding_all", "chain_M_pos", "omit_AA_mask", "residue_idx",
                "pssm_coef", "pssm_bias", "pssm_log_odds_all", "bias_by_res_all",
            ]
            for nm in tens:
                i = names.index(nm)
                fill = -100 if nm == "residue_idx" else (10000.0 if nm == "pssm_log_odds_all" else 0.0)
                cols[nm] = torch.cat([pad_rep(f[i], fill) for f in feats], 0)
            self.timers["featurize"] += time.time() - t0
            t0 = time.time()
            gens = [self.gen_for(c["lane"], b, self.offsets[proteins[b]["name"]], B) for b in range(K)]
            randn_1 = torch.zeros((N, Lmax), device=dev)
            for b, L in enumerate(Ls):
                randn_1[b * B : (b + 1) * B, :L] = torch.randn((B, L), device=dev, generator=gens[b])
            self.timers["rng_setup"] += time.time() - t0
        c.update({"feats": feats, "Ls": Ls, "Lmax": Lmax, "cols": cols, "gens": gens, "randn_1": randn_1})
        return c

    def native(self, c):
        cols, Ls, B, K = c["cols"], c["Ls"], c["B"], c["K"]
        X, S, mask, chain_M, chain_encoding_all, chain_M_pos, residue_idx = (
            cols[k] for k in ["X", "S", "mask", "chain_M", "chain_encoding_all", "chain_M_pos", "residue_idx"]
        )
        with self._stream(self.sN):
            e0 = self._event(self.sN)
            t0 = time.time()
            self._enter(c)
            with torch.no_grad():
                # With --stock_shape_enc, cache the encoder outputs for the batch's later forwards.
                self.encode(X, mask, residue_idx, chain_encoding_all, B, K)
                c["enc_key"], c["enc"] = self._enc_cache_key, self._enc_cache_val
                ev_enc = self._event(self.sN)
                log_probs_nat = self.forward_scores(
                    X, S, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, c["randn_1"], B, K
                )
            mask_for_loss = mask * chain_M * chain_M_pos
            if getattr(self, "stock_shape_enc", False):
                native_score = [
                    (
                        _scores(
                            S[b * B : (b + 1) * B, :L],
                            log_probs_nat.float()[b * B : (b + 1) * B, :L],
                            mask_for_loss[b * B : (b + 1) * B, :L],
                        ),
                        _scores(
                            S[b * B : (b + 1) * B, :L],
                            log_probs_nat.float()[b * B : (b + 1) * B, :L],
                            mask[b * B : (b + 1) * B, :L],
                        ),
                    )
                    for b, L in enumerate(Ls)
                ]
            else:
                native_score = [
                    (_scores(S, log_probs_nat.float(), mask_for_loss), _scores(S, log_probs_nat.float(), mask))
                ]
            c.update(
                {
                    "mask_for_loss": mask_for_loss,
                    "native_score_dev": native_score,
                    "ev_enc": ev_enc,
                    "ev_native": (e0, self._event(self.sN)),
                    "t_native_host": time.time() - t0,
                }
            )
        return c

    def decode(self, c, keep=False):
        """Set up the batch's next sampling round.

        With `keep`, results are cloned because the decode tensors are reused.
        """
        c.setdefault("rounds_out", [])
        c["T"], c["j"] = self.rounds[len(c["rounds_out"])]
        c["keep"] = keep
        c["gen"] = self._decode_steps(c)
        c["done"] = False
        return c

    def more_rounds(self, c):
        """Return True while the batch has sampling rounds left."""
        return len(c.get("rounds_out", [])) < len(self.rounds)

    def _decode_steps(self, c):
        cols, Ls, B, K, N, Lmax, gens = c["cols"], c["Ls"], c["B"], c["K"], c["N"], c["Lmax"], c["gens"]
        dev = self.device
        sD = self.sD[c["lane"]]
        X, S, mask, chain_M, chain_encoding_all, chain_M_pos, residue_idx = (
            cols[k] for k in ["X", "S", "mask", "chain_M", "chain_encoding_all", "chain_M_pos", "residue_idx"]
        )
        if sD is not None:
            sD.wait_event(c["ev_enc"])  # Wait only for this batch's inputs and encoder outputs.
        c["ev_sample0"] = self._event(sD)
        c["t_sample0"] = time.time()
        self.release_step_graphs((K, B, Lmax), lane=c["lane"])  # Free the lane's graphs if the decode shape differs.
        randn_2 = torch.zeros((N, Lmax), device=dev)
        for b, L in enumerate(Ls):
            randn_2[b * B : (b + 1) * B, :L] = torch.randn((B, L), device=dev, generator=gens[b])
        c["randn_2"] = randn_2
        sd = yield from self.sample(
            X, randn_2, S, chain_M, chain_encoding_all, residue_idx, mask, chain_M_pos,
            cols["bias_by_res_all"], gens, Ls, B,
            omit_AA_mask=cols["omit_AA_mask"],
            temperature=c["T"],
            pssm_coef=cols["pssm_coef"],
            pssm_bias=cols["pssm_bias"],
            pssm_log_odds_mask=(cols["pssm_log_odds_all"] > self.pssm_threshold).float(),
        )
        return sd

    def advance(self, c):
        """Enqueue the batch's next decode steps, returning False once all are enqueued."""
        if c["done"]:
            return False
        sD = self.sD[c["lane"]]
        self._lane = c["lane"]
        with self._stream(sD), torch.no_grad():
            self._enter(c)
            try:
                next(c["gen"])
                return True
            except StopIteration as fin:
                sd = fin.value
            if c["keep"]:
                sd = {"S": sd["S"].clone(), "probs": sd["probs"].clone(), "decoding_order": sd["decoding_order"]}
            c.update(
                {
                    "sd": sd,
                    "ev_sample": (c["ev_sample0"], self._event(sD)),
                    "t_sample_host": time.time() - c["t_sample0"],
                    "done": True,
                }
            )
        return False

    def rescore(self, c):
        cols, Ls, B, K, sd = c["cols"], c["Ls"], c["B"], c["K"], c["sd"]
        X, S, mask, chain_M, chain_encoding_all, chain_M_pos, residue_idx = (
            cols[k] for k in ["X", "S", "mask", "chain_M", "chain_encoding_all", "chain_M_pos", "residue_idx"]
        )
        mask_for_loss = c["mask_for_loss"]
        with self._stream(self.sR):
            # Wait only for this batch's sampling and for native() to compute mask_for_loss.
            if self.sR is not None: self.sR.wait_event(c["ev_sample"][1]); self.sR.wait_event(c["ev_native"][1])
            e0 = self._event(self.sR)
            t0 = time.time()
            self._enter(c)
            with torch.no_grad():
                log_probs = self.forward_scores(
                    X, sd["S"], mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, c["randn_2"], B, K,
                    use_input_decoding_order=True,
                    decoding_order=sd["decoding_order"],
                )
            log_probs = log_probs.float()
            if getattr(self, "stock_shape_enc", False):
                # Score each backbone at its own length, since padding changes float32 summation order.
                scores = [
                    (
                        _scores(
                            sd["S"][b * B : (b + 1) * B, :L],
                            log_probs[b * B : (b + 1) * B, :L],
                            mask_for_loss[b * B : (b + 1) * B, :L],
                        ),
                        _scores(
                            sd["S"][b * B : (b + 1) * B, :L],
                            log_probs[b * B : (b + 1) * B, :L],
                            mask[b * B : (b + 1) * B, :L],
                        ),
                    )
                    for b, L in enumerate(Ls)
                ]
            else:
                scores = [(_scores(sd["S"], log_probs, mask_for_loss), _scores(sd["S"], log_probs, mask))]
            c.update(
                {
                    "log_probs": log_probs,
                    "scores_dev": scores,
                    "ev_rescore": (e0, self._event(self.sR)),
                    "t_rescore_host": time.time() - t0,
                }
            )
        # Keep the round's tensors alive until finalize, as streams still read them.
        c["rounds_out"].append(
            {
                k: c[k]
                for k in (
                    "T", "j", "sd", "randn_2", "log_probs", "scores_dev", "ev_sample", "ev_rescore",
                    "t_sample_host", "t_rescore_host",
                )
            }
        )
        return c

    def finalize(self, c, out_dir):
        """Wait for the batch, copy results to the host and write upstream's output files."""
        cols, Ls, B, K, feats, proteins = c["cols"], c["Ls"], c["B"], c["K"], c["feats"], c["proteins"]
        S, chain_M, mask = cols["S"], cols["chain_M"], cols["mask"]
        mask_for_loss, rounds = c["mask_for_loss"], c["rounds_out"]
        if c["ev_rescore"][1] is not None:
            c["ev_rescore"][1].synchronize()
            ms = lambda ev: ev[0].elapsed_time(ev[1]) / 1000.0
            t_nat, t_smp, t_res = (
                ms(c["ev_native"]),
                sum(ms(r["ev_sample"]) for r in rounds),
                sum(ms(r["ev_rescore"]) for r in rounds),
            )
        else:
            t_nat, t_smp, t_res = (
                c["t_native_host"],
                sum(r["t_sample_host"] for r in rounds),
                sum(r["t_rescore_host"] for r in rounds),
            )
        self.timers["encoder_fwd"] += t_nat
        self.timers["sample"] += t_smp
        self.timers["rescore"] += t_res
        t0 = time.time()
        native_score = np.concatenate([a.cpu().numpy() for a, _ in c["native_score_dev"]])
        global_native_score = np.concatenate([g.cpu().numpy() for _, g in c["native_score_dev"]])
        host = [
            (
                r["T"],
                r["j"],
                np.concatenate([a.cpu().numpy() for a, _ in r["scores_dev"]]),
                np.concatenate([g.cpu().numpy() for _, g in r["scores_dev"]]),
                r["sd"]["S"].cpu().numpy(),
                r["sd"]["probs"].cpu().numpy(),
                r["log_probs"].cpu().numpy(),
            )
            for r in rounds
        ]
        S_np = S.cpu().numpy()
        mfl_np = mask_for_loss.cpu().numpy()
        chain_M_np = chain_M.cpu().numpy()
        os.makedirs(os.path.join(out_dir, "seqs"), exist_ok=True)
        if self.save_probs:
            os.makedirs(os.path.join(out_dir, "probs"), exist_ok=True)
        if self.save_score:
            os.makedirs(os.path.join(out_dir, "scores"), exist_ok=True)
        for b, (p, f, L) in enumerate(zip(proteins, feats, Ls)):
            rows = slice(b * B, (b + 1) * B)
            name_ = p["name"]
            # The `--fused_draw` kernel does not reject negative or NaN probabilities.
            if not all((h[5][rows, :L][mfl_np[rows, :L] > 0] >= 0).all() for h in host):
                sys.exit(
                    "inputs: stopped at backbone %s because some amino acid probabilities are negative or NaN. Check "
                    "its coordinates, the weights, the temperature, any omitted amino acids, bias or PSSM values, "
                    "and that --pssm_multi is between 0 and 1" % name_
                )
            masked_chain_length_list = f[9][0]
            masked_list = f[8][0]
            visible_list = f[7][0]
            chain_list = f[6]
            chain_M_b = chain_M_np[rows, :L]
            lines = []
            native_seq = _S_to_seq(S_np[b * B, :L], chain_M_b[0])
            start = end = 0
            loa = []
            for ml in masked_chain_length_list:
                end += ml
                loa.append(native_seq[start:end])
                start = end
            native_seq = "".join(list(np.array(loa)[np.argsort(masked_list)]))
            l0 = 0
            for mc in list(np.array(masked_chain_length_list)[np.argsort(masked_list)])[:-1]:
                l0 += mc
                native_seq = native_seq[:l0] + "/" + native_seq[l0:]
                l0 += 1
            pm = [masked_list[i] for i in np.argsort(masked_list)]
            pv = [visible_list[i] for i in np.argsort(visible_list)]
            header = (
                ">{}, score={}, global_score={}, fixed_chains={}, "
                "designed_chains={}, model_name={}, git_hash={}, seed={}\n"
                "{}\n"
            ).format(
                name_, fmt4(native_score[rows].mean()), fmt4(global_native_score[rows].mean()), pv, pm, self.model_name,
                self.commit, self.seed, native_seq,
            )
            for T, j, scores, global_scores, Ss_np, probs_np, lp_np in host:
                if native_header_due(T, j, self.rounds[0][0]):
                    lines.append(header)
                for b_ix in range(B):
                    r = b * B + b_ix
                    # Use float32 sums and quotient to match upstream's seq_recovery exactly.
                    srr = np.float32(
                        np.sum((S_np[r, :L] == Ss_np[r, :L]).astype(np.float32) * mfl_np[r, :L], dtype=np.float32)
                    ) / np.float32(np.sum(mfl_np[r, :L], dtype=np.float32))
                    seq = _S_to_seq(Ss_np[r, :L], chain_M_b[b_ix])
                    start = end = 0
                    loa = []
                    for ml in masked_chain_length_list:
                        end += ml
                        loa.append(seq[start:end])
                        start = end
                    seq = "".join(list(np.array(loa)[np.argsort(masked_list)]))
                    l0 = 0
                    for mc in list(np.array(masked_chain_length_list)[np.argsort(masked_list)])[:-1]:
                        l0 += mc
                        seq = seq[:l0] + "/" + seq[l0:]
                        l0 += 1
                    lines.append(
                        ">T={}, sample={}, score={}, global_score={}, seq_recovery={}\n{}\n".format(
                            T, j * B + b_ix + 1, fmt4(scores[r]), fmt4(global_scores[r]), fmt4(srr), seq
                        )
                    )
            with open(os.path.join(out_dir, "seqs", name_ + ".fa"), "w") as fh:
                fh.write("".join(lines))
            # Save scores of all rounds, as in upstream's `if args.save_score: np.savez(score_file,
            # score=np.array(score_list, np.float32), ...)`.
            if self.save_score:
                np.savez(
                    os.path.join(out_dir, "scores", name_ + ".npz"),
                    score=np.array(np.concatenate([h[2][rows] for h in host]), np.float32),
                    global_score=np.array(np.concatenate([h[3][rows] for h in host]), np.float32),
                )
            # Save arrays of all rounds, as in upstream's `if args.save_probs: np.savez(probs_file, ...)`.
            if self.save_probs:
                # Upstream stores one chain list per batch row.
                np.savez(
                    os.path.join(out_dir, "probs", name_ + ".npz"),
                    probs=np.array(np.concatenate([h[5][rows, :L] for h in host]), np.float32),
                    log_probs=np.array(np.concatenate([h[6][rows, :L] for h in host]), np.float32),
                    S=np.array(np.concatenate([h[4][rows, :L] for h in host]), np.int32),
                    mask=mfl_np[rows, :L],
                    chain_order=list(chain_list) * B,
                )
        self.timers["d2h_write"] += time.time() - t0
        if self._enc_cache_key == c.get("enc_key"): self._enc_cache_key = self._enc_cache_val = None
        return {"names": [p["name"] for p in proteins], "n": K, "n_seqs": K * B * len(host), "Ls": Ls}

    def run_batch(self, proteins, chain_id_dict, out_dir, B=8):
        c = self.decode(self.native(self.prep(proteins, chain_id_dict, B)), keep=len(self.rounds) > 1)
        while self.advance(c): pass
        while self.more_rounds(self.rescore(c)):
            self.decode(c, keep=True)
            while self.advance(c): pass
        return self.finalize(c, out_dir)

    def run_pipelined(self, batches, chain_id_dict, out_dir, B=8):
        """Pipeline batches across decode streams, yielding each batch's record when it finishes."""
        if not batches:
            return
        yield self.run_batch(batches[0], chain_id_dict, out_dir, B)
        if self.sN is None:
            for batch in batches[1:]:
                yield self.run_batch(batch, chain_id_dict, out_dir, B)
            return
        todo = list(batches[1:])
        live = []
        waiting = []
        while todo or live or waiting:
            while todo and len(live) < self.lanes:
                lane = min(set(range(self.lanes)) - {c["lane"] for c in live})
                live.append(self.decode(self.native(self.prep(todo.pop(0), chain_id_dict, B, lane)), keep=True))
            for c in list(live):
                if not self.advance(c):
                    if len(c.get("rounds_out", [])) + 1 < len(self.rounds):
                        self.decode(self.rescore(c), keep=True)
                    else:
                        live.remove(c)
                        waiting.append(self.rescore(c))
            while waiting and (not live or waiting[0]["ev_rescore"][1].query()):
                yield self.finalize(waiting.pop(0), out_dir)

    def encode(self, X, mask, residue_idx, chain_encoding_all, B, K):
        """Run the encoder and return (h_V, h_E, E_idx) for N = K*B rows.

        Without --stock_shape_enc, padded backbones may not match upstream bitwise.
        """
        model = self.model

        def run_encoder(X, mask, residue_idx, chain_encoding_all):
            E, E_idx = model.features(X, mask, residue_idx, chain_encoding_all)
            h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device, dtype=E.dtype)
            h_E = model.W_e(E)
            del E
            mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
            mask_attend = mask.unsqueeze(-1) * mask_attend
            for layer in model.encoder_layers:
                h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)
            return h_V, h_E, E_idx

        Ls = getattr(self, "_cur_Ls", None)
        if getattr(self, "stock_shape_enc", False) and Ls is not None:
            key = (
                X.data_ptr(), tuple(X.shape), mask.data_ptr(), residue_idx.data_ptr(), chain_encoding_all.data_ptr(),
                tuple(Ls), B, K, getattr(self, "_batch_serial", 0),
            )
            if getattr(self, "_enc_cache_key", None) == key:
                self.graph_stats["enc_cache_hits"] = self.graph_stats.get("enc_cache_hits", 0) + 1
                return self._enc_cache_val
            Lmax = X.shape[1]
            N = K * B
            out = None
            with self.autocast():
                for bb in range(K):
                    L = Ls[bb]
                    rows = slice(bb * B, (bb + 1) * B)
                    hV, hE, Ib = run_encoder(
                        X[rows, :L], mask[rows, :L], residue_idx[rows, :L], chain_encoding_all[rows, :L]
                    )
                    if out is None:
                        # Pad positions are zero, and their E_idx entries are their own index.
                        # Filling in place avoids a second copy of h_E.
                        h_V_all = torch.zeros((N, Lmax, hV.shape[2]), device=hV.device, dtype=hV.dtype)
                        h_E_all = torch.zeros((N, Lmax) + tuple(hE.shape[2:]), device=hE.device, dtype=hE.dtype)
                        E_idx_all = (
                            torch.arange(Lmax, device=Ib.device, dtype=Ib.dtype)[None, :, None]
                            .expand(N, Lmax, Ib.shape[2])
                            .contiguous()
                        )
                        out = (h_V_all, h_E_all, E_idx_all)
                    h_V_all[rows, :L] = hV; h_E_all[rows, :L] = hE; E_idx_all[rows, :L] = Ib
            self._enc_cache_key, self._enc_cache_val = key, out
            return out
        with self.autocast():
            h_V, h_E, E_idx = run_encoder(X, mask, residue_idx, chain_encoding_all)
        return h_V, h_E, E_idx

    def release_step_graphs(self, key=None, lane=None):
        """Free a lane's decode graphs and tensors unless the next batch has the same shape."""
        lanes = range(self.lanes) if lane is None else [lane]
        if key is None:
            self._fwd_slots, self._fwd_pools = {}, {}
        dropped = False
        for l in lanes:
            slot = self._slots[l]
            if slot is None or (key is not None and slot["key"] == key):
                continue
            slot["graphs"].clear()
            self._slots[l] = None
            dropped = True
        if dropped and self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def scores_per_backbone(self, K):
        return bool(getattr(self, "stock_shape_enc", False) and getattr(self, "_cur_Ls", None) is not None and K > 1)

    def forward_scores(
        self, X, S, mask, chain_M, residue_idx, chain_encoding_all, randn, B, K,
        use_input_decoding_order=False,
        decoding_order=None,
    ):
        """Score sequences as in ProteinMPNN.forward (upstream's code, verbatim, after the encoder)."""
        model = self.model
        device = X.device
        Ls = getattr(self, "_cur_Ls", None)
        if self.scores_per_backbone(K):
            # Run each backbone on its unpadded [B, L] rows so the kernels match upstream's. Encoder
            # outputs come from upstream's code in encode(), and the decoder half is upstream's
            # post-encoder code (decoder_scores) on those rows.
            Lmax = X.shape[1]
            out = None
            h_V_all, h_E_all, E_idx_all = self.encode(X, mask, residue_idx, chain_encoding_all, B, K)
            with self.autocast():
                for bb in range(K):
                    L = Ls[bb]
                    rows = slice(bb * B, (bb + 1) * B)
                    dec = (
                        decoding_order[rows, :L].contiguous()
                        if (use_input_decoding_order and decoding_order is not None)
                        else None
                    )
                    lp = self.scoring_forward(
                        h_V_all[rows, :L].contiguous(),
                        h_E_all[rows, :L].contiguous(),
                        E_idx_all[rows, :L].contiguous(),
                        S[rows, :L].contiguous(),
                        mask[rows, :L].contiguous(),
                        chain_M[rows, :L].contiguous(),
                        randn[rows, :L].contiguous(),
                        use_input_decoding_order=use_input_decoding_order,
                        decoding_order=dec,
                    )
                    if out is None:
                        out = torch.zeros((K * B, Lmax, lp.shape[2]), device=lp.device, dtype=lp.dtype)
                    out[rows, :L] = lp  # Copy `lp` now, since the next graph replay may overwrite it.
            return out
        if not getattr(self, "stock_shape_enc", False):
            with self.autocast():
                return model(
                    X,
                    S,
                    mask,
                    chain_M,
                    residue_idx,
                    chain_encoding_all,
                    randn,
                    use_input_decoding_order=use_input_decoding_order,
                    decoding_order=decoding_order,
                )
        h_V, h_E, E_idx = self.encode(X, mask, residue_idx, chain_encoding_all, B, K)
        with self.autocast():
            return self.decoder_scores(
                h_V,
                h_E,
                E_idx,
                S,
                mask,
                chain_M,
                randn,
                use_input_decoding_order=use_input_decoding_order,
                decoding_order=decoding_order,
            )

    def decoder_scores(
        self, h_V, h_E, E_idx, S, mask, chain_M, randn, use_input_decoding_order=False, decoding_order=None
    ):
        """Decode as in ProteinMPNN.forward after its encoder (upstream's code, verbatim)."""
        model = self.model
        h_S = model.W_s(S)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)
        chain_M = chain_M * mask
        if not use_input_decoding_order:
            decoding_order = torch.argsort((chain_M + 0.0001) * (torch.abs(randn)))
        mask_attend = decoding_order_mask(decoding_order, E_idx)
        mask_1D = mask.view([mask.size(0), mask.size(1), 1, 1])
        mask_bw = mask_1D * mask_attend
        mask_fw = mask_1D * (1. - mask_attend)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder
        for layer in model.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            h_V = layer(h_V, h_ESV, mask)
        logits = model.W_out(h_V)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs

    FWD_GRAPHS_KEPT = 2

    def scoring_forward(
        self, hVb, hEb, Ib, Sb, maskb, chain_Mb, randnb, use_input_decoding_order=False, decoding_order=None
    ):
        """Run decoder_scores for one backbone, using a CUDA graph for repeated shapes if enabled."""
        kind = "res" if use_input_decoding_order else "nat"
        if hVb.device.type != "cuda" or not (self.single_graph and self.graph_rng):
            return self.decoder_scores(hVb, hEb, Ib, Sb, maskb, chain_Mb, randnb, use_input_decoding_order=use_input_decoding_order, decoding_order=decoding_order)
        slots = self._fwd_slots.setdefault(kind, {})
        key = (int(hVb.shape[0]), int(hVb.shape[1]), int(Ib.shape[2]))
        sl = slots.get(key)
        if sl is None:  # Run the first call eagerly, as the warm-up that graph capture needs.
            slots[key] = {"seen": 1}
            return self.decoder_scores(hVb, hEb, Ib, Sb, maskb, chain_Mb, randnb, use_input_decoding_order=use_input_decoding_order, decoding_order=decoding_order)
        args = (hVb, hEb, Ib, Sb, maskb, chain_Mb, randnb) + ((decoding_order,) if use_input_decoding_order else ())
        if "graph" not in sl:
            captured = [k_ for k_, v_ in slots.items() if "graph" in v_]
            while len(captured) >= self.FWD_GRAPHS_KEPT:
                self._fwd_streams.append(slots.pop(captured.pop(0))["stream"])
            st = [a.clone() for a in args]
            # Graphs of one `kind` share a memory pool, since they replay one at a time on one stream.
            pool = self._fwd_pools.setdefault(kind, torch.cuda.graph_pool_handle())
            g = torch.cuda.CUDAGraph()
            on = self._fwd_streams.pop()
            with torch.cuda.graph(g, pool=pool, stream=on):
                out = self.decoder_scores(
                    *st[:7],
                    use_input_decoding_order=use_input_decoding_order,
                    decoding_order=(st[7] if use_input_decoding_order else None),
                )
            sl.update({"graph": g, "static": st, "out": out, "stream": on})
            self.graph_stats["captures"] += 1
        else:
            for dst, src in zip(sl["static"], args):
                dst.copy_(src)
        sl["graph"].replay()
        self.graph_stats["replays"] += 1
        return sl["out"]

    def dec_layer(self, layer, h_V_t, h_ESV_t, mask_t, B, K):
        if not self.chunk_gemm or K == 1:
            return layer(h_V_t, h_ESV_t, mask_V=mask_t)
        if getattr(self, "hybrid_active", False):
            Kn = int(h_ESV_t.shape[-2])
            groups = hybrid_groups(K, B, self.hybrid_group_rows)
            if all((B, g, Kn) in self.hybrid_cells_ok for g in groups):
                if len(groups) == 1:
                    return self.dec_layer_hybrid(layer, h_V_t, h_ESV_t, mask_t, B, K)
                outs, b0 = [], 0
                for g in groups:
                    rows = slice(b0 * B, (b0 + g) * B)
                    b0 += g
                    outs.append(
                        self.dec_layer_hybrid(layer, h_V_t[rows], h_ESV_t[rows], mask_t[rows], B, g)
                        if g > 1
                        else layer(h_V_t[rows], h_ESV_t[rows], mask_V=mask_t[rows])
                    )
                return torch.cat(outs, 0)
        return torch.cat(
            [
                layer(h_V_t[b * B : (b + 1) * B], h_ESV_t[b * B : (b + 1) * B], mask_V=mask_t[b * B : (b + 1) * B])
                for b in range(K)
            ],
            0,
        )

    hybrid_active = False
    hybrid_cells_ok = frozenset()
    hybrid_group_rows = None  # Row limit for one batched message GEMM on this GPU, or None.

    def decide_hybrid(self, B, Ks, Kn, requested):
        """Decide whether to enable --hybrid_gemm for this job.

        Batching the message GEMMs (W1, W2, W3 and the neighbor sum) over K backbones changes the
        GEMM's M from B*Kn to K*B*Kn. Results are unchanged only if the kernels the libraries select
        for both shapes accumulate identically. That depends on the device model, SM architecture,
        dtype and (B, K, Kn), and on the torch, CUDA and cuBLAS versions.

        This method is called once, before any output, with every (B, K, Kn) decode-step shape the
        job will use. It runs each decoder layer both ways on random tensors of those shapes, after
        any split by hybrid_groups. It uses a private generator, so upstream's random numbers are
        unaffected. The optimization is enabled for the whole process only if every shape gives
        bit-identical results. The decision never changes mid-job. Unchecked shapes fall back to
        upstream's shape.
        """
        dev = next(self.model.parameters()).device
        self.hybrid_group_rows = (
            HYBRID_GROUP_ROWS.get(tuple(torch.cuda.get_device_capability(dev))) if dev.type == "cuda" else None
        )
        cell = {
            "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "sm_arch": ("sm_%d%d" % torch.cuda.get_device_capability(dev)) if dev.type == "cuda" else "n/a",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cublas_workspace_cfg": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "dtype": "fp32",
            "B": B,
            "Kn": Kn,
            "K_values": sorted(set(Ks)),
            "requested": bool(requested),
        }
        groups = {K: hybrid_groups(K, B, self.hybrid_group_rows) for K in sorted(set(Ks))}
        if self.hybrid_group_rows is not None:
            cell.update(
                {
                    "group_rows_ceiling": self.hybrid_group_rows,
                    "groups": {str(K): gs for K, gs in groups.items() if gs != [K]},
                }
            )
        if not requested:
            cell.update({"verdict": "not requested", "cells": {}})
            self.hybrid_active = False
            self.hybrid_cells_ok = frozenset()
            self.hybrid_probe_record = cell
            return cell
        results = {}
        maxd = 0.0
        g = torch.Generator(device=dev)
        g.manual_seed(12345)
        with torch.no_grad(), self.autocast():
            for K in sorted({g for gs in groups.values() for g in gs}):
                if K == 1:
                    results["%d,%d,%d" % (B, K, Kn)] = True
                    continue
                ok = True
                for layer in self.model.decoder_layers:
                    H = layer.W1.out_features
                    In = layer.W1.in_features
                    h_V = torch.randn((K * B, 1, H), device=dev, generator=g)
                    h_E = torch.randn((K * B, 1, Kn, In - H), device=dev, generator=g)
                    mask_V = (torch.rand((K * B, 1), device=dev, generator=g) > 0.1).float()
                    hyb = self.dec_layer_hybrid(layer, h_V, h_E, mask_V, B, K)
                    ref = torch.cat(
                        [
                            layer(
                                h_V[b * B : (b + 1) * B], h_E[b * B : (b + 1) * B], mask_V=mask_V[b * B : (b + 1) * B]
                            )
                            for b in range(K)
                        ],
                        0,
                    )
                    if not torch.equal(hyb, ref):
                        ok = False
                        maxd = max(maxd, (hyb.float() - ref.float()).abs().max().item())
                results["%d,%d,%d" % (B, K, Kn)] = ok
        allok = all(results.values())
        cell.update(
            {
                "cells": results,
                "max_abs_diff": maxd,
                "verdict": "PROBE PASS -> batched matrix multiplication is enabled"
                if allok
                else (
                    "PROBE FAIL -> batched matrix multiplication doesn't give identical results on this device with "
                    "these settings. Continuing without it (slower, same results)"
                ),
            }
        )
        self.hybrid_active = allok
        self.hybrid_cells_ok = (
            frozenset(tuple(int(x) for x in k.split(",")) for k, v in results.items() if v) if allok else frozenset()
        )
        self.hybrid_probe_record = cell
        print("hybrid_gemm: " + cell["verdict"], flush=True)
        return cell

    def decide_fused_draw(self, B, requested, dtype=torch.float32, n_steps=16, K=4):
        """Check at start-up that the fused draw kernel matches torch.multinomial bitwise."""
        cell = {
            "requested": bool(requested),
            "triton": HAVE_TRITON,
            "device": str(self.device),
            "B": B,
            "steps": n_steps,
            "dtype": str(dtype),
        }
        if not requested:
            cell["verdict"] = "not requested"
            self.fused_draw = False
            return cell
        if self.device.type != "cuda" or not HAVE_TRITON:
            cell["verdict"] = "PROBE FAIL -> batched sampling needs " + (
                "a GPU" if self.device.type != "cuda" else "the triton package, which is missing or too old"
            )
            self.fused_draw = False
            print("fused_draw: %s" % cell["verdict"], flush=True)
            return cell
        dev = self.device
        A = 21
        gp = make_gen(dev, 12345, 0)
        torch.multinomial(torch.full((B, A), 1.0 / A, device=dev, dtype=dtype), 1, generator=gp)
        inc = int(gp.get_offset())
        try:
            gcpu = torch.Generator().manual_seed(4321)
            offs = [40 + 1000 * b + 4 * b for b in range(K)]
            gens = [make_gen(dev, self.seed, o) for o in offs]
            seed_t = torch.full((K,), self.seed, dtype=torch.int64, device=dev)
            off_t = torch.tensor(offs, dtype=torch.int64, device=dev)
            ndraw = torch.zeros(K, dtype=torch.int64, device=dev)
            active = torch.ones(K, dtype=torch.int64, device=dev)
            logits = torch.randn(n_steps, K * B, A, generator=gcpu) * 3
            logits[::3, :, :5] = -1e9
            logits[::7, 1] = -1e9
            logits[::7, 1, 4] = 0.0
            probs_all = F.softmax(logits.to(dev).to(dtype), -1)
            ref = torch.zeros((n_steps, K * B), dtype=torch.int64, device=dev)
            out = torch.full((n_steps, K * B), -1, dtype=torch.int64, device=dev)
            for step in range(n_steps):
                probs = probs_all[step]
                for b in range(K): ref[step, b*B:(b+1)*B] = torch.multinomial(probs[b*B:(b+1)*B], 1, generator=gens[b])[:, 0]
                _fused_draw_kernel[(K,)](
                    probs,
                    out[step],
                    seed_t,
                    off_t,
                    ndraw,
                    active,
                    B=B,
                    BP=_pow2(B),
                    A=A,
                    AP=32,
                    INC=inc,
                    F64=(dtype == torch.float64),
                )
            bad = int((ref != out).any(dim=1).sum().item())
        except Exception as e:
            if isinstance(e, MemoryError) or "out of memory" in str(e).lower(): raise   # Let out-of-memory errors propagate rather than fail the probe.
            cell.update({"verdict": "PROBE FAIL -> batched sampling could not start (%s: %s)" % (type(e).__name__, str(e).splitlines()[0][:120] if str(e) else ""), "error": type(e).__name__})
            self.fused_draw = False
            print("fused_draw: %s" % cell["verdict"], flush=True)
            return cell
        offs_ok = all(int(g.get_offset()) == o + n_steps * inc for g, o in zip(gens, offs)) and bool(
            (ndraw == n_steps).all().item()
        )
        ok = bad == 0 and offs_ok
        cell.update(
            {
                "mismatched_steps": bad,
                "offsets_ok": offs_ok,
                "inc": inc,
                "torch": torch.__version__,
                "triton": triton.__version__,
                "verdict": "PROBE PASS -> batched sampling matches PyTorch's sampler on this GPU"
                if ok
                else "PROBE FAIL -> batched sampling doesn't match PyTorch's sampler on this GPU with these settings",
            }
        )
        self.fused_draw = ok
        self.draw_inc = inc
        print("fused_draw: " + cell["verdict"], flush=True)
        return cell

    def dec_layer_hybrid(self, layer, h_V, h_E, mask_V, B, K):
        """Run a decoder layer with the message GEMMs batched across backbones.

        This is DecLayer.forward (stock code) with the message GEMMs W1/W2/W3 run on all K*B rows of
        a GEMM group at once (cuBLAS picks a kernel that accumulates like the one for B rows at
        these shapes: M = rows*Kn >= 384, up to the card's row ceiling HYBRID_GROUP_ROWS — bitwise
        in the kit's GEMM-group probe and in the end-to-end per-step probs), and only the small M=B
        GEMMs (dense.W_in/W_out) chunked per backbone (those DO change kernel with M).
        LayerNorms/GELU/sum are row-local elementwise/reduction ops with row-independent results.
        """
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_E.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_E], -1)
        h_message = layer.W3(layer.act(layer.W2(layer.act(layer.W1(h_EV)))))
        dh = torch.sum(h_message, -2) / layer.scale
        h_V = layer.norm1(h_V + layer.dropout1(dh))
        dh = torch.cat([layer.dense(h_V[b * B : (b + 1) * B]) for b in range(K)], 0)
        h_V = layer.norm2(h_V + layer.dropout2(dh))
        if mask_V is not None:
            mask_V = mask_V.unsqueeze(-1)
            h_V = mask_V * h_V
        return h_V

    def w_out(self, h_V_t, B, K):
        if not self.chunk_gemm or K == 1:
            return self.model.W_out(h_V_t)
        return torch.cat([self.model.W_out(h_V_t[b * B : (b + 1) * B]) for b in range(K)], 0)

    def autocast(self):
        return torch.autocast("cuda", enabled=False)

    # Batched form of upstream's sample(), with one generator per backbone.
    def sample(
        self, X, randn, S_true, chain_mask, chain_encoding_all, residue_idx, mask, chain_M_pos,
        bias_by_res, gens, Ls, B,
        omit_AA_mask=None,
        temperature=None,
        pssm_coef=None,
        pssm_bias=None,
        pssm_log_odds_mask=None,
    ):
        model = self.model
        device = X.device
        K = len(Ls)
        N, Lmax = X.shape[0], X.shape[1]
        temperature = self.T if temperature is None else temperature
        if pssm_coef is None:
            pssm_coef = torch.zeros((N, Lmax), device=device)
            pssm_bias = torch.zeros((N, Lmax, 21), device=device)
            pssm_log_odds_mask = torch.ones((N, Lmax, 21), device=device)
        omit_AA_mask_flag = omit_AA_mask is not None
        h_V, h_E, E_idx = self.encode(X, mask, residue_idx, chain_encoding_all, B, K)
        h_V = h_V.float()
        h_E = h_E.float()
        chain_mask = chain_mask * chain_M_pos * mask
        # Argsort each backbone at its own length as upstream does, then append pad positions last.
        decoding_order = torch.zeros((N, Lmax), dtype=torch.int64, device=device)
        for b, L in enumerate(Ls):
            rows = slice(b * B, (b + 1) * B)
            decoding_order[rows, :L] = torch.argsort((chain_mask[rows, :L] + 0.0001) * (torch.abs(randn[rows, :L])))
            if L < Lmax:
                decoding_order[rows, L:] = torch.arange(L, Lmax, device=device)[None, :]
        # `order_masks` uses upstream's code, and its temporaries are freed on return.
        mask_bw, mask_fw = self.order_masks(decoding_order, E_idx, mask)
        all_probs = torch.zeros((N, Lmax, 21), device=device, dtype=torch.float32)
        h_S = torch.zeros_like(h_V, device=device)
        S = torch.zeros((N, Lmax), dtype=torch.int64, device=device)
        h_V_stack = [h_V] + [torch.zeros_like(h_V, device=device) for _ in range(len(model.decoder_layers))]
        constant, constant_bias = self.constant, self.constant_bias
        # Upstream skips a step only if all B rows are at positions with mask == 0.
        draw_ok = []
        for b, L in enumerate(Ls):
            m = mask[b * B : (b + 1) * B, :L]
            mg = torch.gather(m, 1, decoding_order[b * B : (b + 1) * B, :L])
            draw_ok.append((~(mg == 0).all(dim=0)).tolist())
        masked_steps = [[(t_ < L and not draw_ok[b][t_]) for t_ in range(Lmax)] for b, L in enumerate(Ls)]
        v = locals()
        sd = yield from self.decode_loop(v)
        return sd

    @staticmethod
    def order_masks(decoding_order, E_idx, mask):
        """Build the decoder masks with upstream's code from ProteinMPNN.sample.

        Returns (mask_bw, mask_fw), each [N, L, Kn, 1].
        """
        mask_attend = decoding_order_mask(decoding_order, E_idx)
        mask_1D = mask.view([mask.size(0), mask.size(1), 1, 1])
        mask_bw = mask_1D * mask_attend
        mask_fw = mask_1D * (1. - mask_attend)
        return mask_bw, mask_fw

    def decode_loop(self, v):
        model = self.model
        device = self.device
        E_idx, h_E, S_true, chain_mask, mask, bias_by_res = (
            v["E_idx"],
            v["h_E"],
            v["S_true"],
            v["chain_mask"],
            v["mask"],
            v["bias_by_res"],
        )
        h_V_stack, mask_bw, mask_fw, all_probs, decoding_order, gens, Ls, B = (
            v["h_V_stack"], v["mask_bw"], v["mask_fw"], v["all_probs"], v["decoding_order"], v["gens"], v["Ls"], v["B"],
        )
        draw_ok = v["draw_ok"]
        masked_steps = v["masked_steps"]
        K = len(Ls)
        omit_AA_mask = v["omit_AA_mask"]
        omit_flag = v["omit_AA_mask_flag"]
        T = v["temperature"]
        pssm_coef_new, pssm_bias_new, pssm_log_odds_mask_new = v["pssm_coef"], v["pssm_bias"], v["pssm_log_odds_mask"]
        N, Lmax, Kn = E_idx.shape[0], E_idx.shape[1], E_idx.shape[2]
        H = h_E.shape[-1]
        dec_T_new = decoding_order.t().contiguous()  # [Lmax, N]
        # Decode state for one shape. Captured graphs read these tensors, so new batches copy into them.
        key = (K, B, Lmax)
        slot = self._slots[self._lane]
        if slot is None or slot["key"] != key:
            slot = {"key": key, "graphs": {}, "keep_cache": {}, "warm_shape": None,
                    "pool": torch.cuda.graph_pool_handle() if device.type == "cuda" else None, "stream": self.sC[self._lane],
                    "E_idx": E_idx.clone(), "h_E": h_E.clone(), "S_true": S_true.clone(), "chain_mask": chain_mask.clone(), "mask": mask.clone(), "bias_by_res": bias_by_res.clone(),
                    "mask_bw": mask_bw.clone(), "mask_fw": mask_fw.clone(), "dec_T": dec_T_new.clone(),
                    "pssm_coef": pssm_coef_new.clone(), "pssm_bias": pssm_bias_new.clone(), "pssm_log_odds_mask": pssm_log_odds_mask_new.clone(),
                    "omit_AA_mask": omit_AA_mask.clone() if omit_AA_mask is not None else None,
                    "h_V_stack": [h.clone() for h in h_V_stack], "all_probs": all_probs.clone(), "h_S": v["h_S"].clone(), "S": v["S"].clone(),
                    "zeros_EX": torch.zeros((N, 1, Kn, H), device=device, dtype=h_E.dtype),
                    "t_static": torch.zeros((N,), dtype=torch.int64, device=device), "step_idx": torch.zeros((), dtype=torch.int64, device=device),
                    "rng_seed": torch.full((K,), int(self.seed), dtype=torch.int64, device=device), "rng_off": torch.zeros((K,), dtype=torch.int64, device=device),
                    "ndraw": torch.zeros((K,), dtype=torch.int64, device=device), "active_cache": {},
                    "ar": torch.arange(N, device=device)}
            self._slots[self._lane] = slot
        else:
            for nm, src in (
                ("E_idx", E_idx), ("h_E", h_E), ("S_true", S_true), ("chain_mask", chain_mask), ("mask", mask),
                ("bias_by_res", bias_by_res), ("mask_bw", mask_bw), ("mask_fw", mask_fw), ("dec_T", dec_T_new),
                ("pssm_coef", pssm_coef_new), ("pssm_bias", pssm_bias_new),
                ("pssm_log_odds_mask", pssm_log_odds_mask_new),
            ):
                slot[nm].copy_(src)
            if omit_AA_mask is not None:
                slot["omit_AA_mask"].copy_(omit_AA_mask)
            slot["h_V_stack"][0].copy_(h_V_stack[0])
            for h in slot["h_V_stack"][1:]:
                h.zero_()
            slot["all_probs"].zero_(); slot["h_S"].zero_(); slot["S"].zero_()
        E_idx, h_E, S_true, chain_mask, mask, bias_by_res, mask_bw, mask_fw, omit_AA_mask = (
            slot[k]
            for k in (
                "E_idx", "h_E", "S_true", "chain_mask", "mask", "bias_by_res", "mask_bw", "mask_fw", "omit_AA_mask",
            )
        )
        pssm_coef, pssm_bias, pssm_log_odds_mask = slot["pssm_coef"], slot["pssm_bias"], slot["pssm_log_odds_mask"]
        pssm_multi, pssm_bias_flag, pssm_log_odds_flag = (
            self.pssm_multi,
            bool(self.pssm_bias_flag),
            bool(self.pssm_log_odds_flag),
        )
        h_V_stack, all_probs, h_S, S, zeros_EX = (
            slot["h_V_stack"],
            slot["all_probs"],
            slot["h_S"],
            slot["S"],
            slot["zeros_EX"],
        )
        h_V_enc = h_V_stack[0]
        constant, constant_bias = self.constant, self.constant_bias
        nL = len(model.decoder_layers)
        ar = slot["ar"]
        ctx = self.cache_enc_ctx
        probs_dtype = torch.promote_types(torch.float32, self.constant_bias.dtype)

        # Step kinds: 0 = skipped by upstream, 1 = padding, 2 = decode and draw.
        def kind(b, t_):
            if t_ >= Ls[b]:
                return 1
            return 0 if masked_steps[b][t_] else 2

        all_masked_t = [all(kind(b, t_) != 2 for b in range(K)) for t_ in range(Lmax)]
        row_of_bb = torch.arange(N, device=device) // B
        dec_T = slot["dec_T"]  # [Lmax, N]

        def step_core(t):
            """Run the decoder at positions t [N] and return (probs [N, 21], chain_mask_gathered)."""
            chain_mask_gathered = chain_mask[ar, t][:, None]
            bias_by_res_gathered = bias_by_res[ar, t]
            E_idx_t = E_idx[ar, t][:, None]
            h_E_t = h_E[ar, t][:, None]
            h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
            if ctx:
                mask_fw_t = mask_fw[ar, t][:, None]
                mask_bw_t = mask_bw[ar, t][:, None]
            else:
                mask_fw_t = torch.gather(mask_fw, 1, t[:, None, None, None].repeat(1, 1, Kn, mask_fw.shape[-1]))
                mask_bw_t = torch.gather(mask_bw, 1, t[:, None, None, None].repeat(1, 1, Kn, mask_bw.shape[-1]))
            # Build upstream's h_EXV_encoder_fw[:, t] for this position only.
            h_EXV_encoder_t = mask_fw_t * cat_neighbors_nodes(h_V_enc, torch.cat([h_E_t, zeros_EX], -1), E_idx_t)
            mask_t = mask[ar, t][:, None]
            with self.autocast():
                for l, layer in enumerate(model.decoder_layers):
                    h_ESV_decoder_t = cat_neighbors_nodes(h_V_stack[l], h_ES_t, E_idx_t)
                    h_V_t = h_V_stack[l][ar, t][:, None]
                    h_ESV_t = mask_bw_t * h_ESV_decoder_t + h_EXV_encoder_t
                    h_V_stack[l + 1][ar, t] = self.dec_layer(layer, h_V_t, h_ESV_t, mask_t, B, K).float()[:, 0]
                h_V_t = h_V_stack[-1][ar, t]
                logits = self.w_out(h_V_t, B, K).float() / T
            probs = F.softmax(
                logits - constant[None, :] * 1e8 + constant_bias[None, :] / T + bias_by_res_gathered / T, dim=-1
            )
            if pssm_bias_flag:  # Follows upstream sample(): the --pssm_bias_flag statements.
                pssm_coef_gathered = pssm_coef[ar, t]
                pssm_bias_gathered = pssm_bias[ar, t]
                probs = (1 - pssm_multi * pssm_coef_gathered[:, None]) * probs + pssm_multi * pssm_coef_gathered[
                    :, None
                ] * pssm_bias_gathered
            if pssm_log_odds_flag:  # Follows upstream sample(): the --pssm_log_odds_flag statements.
                pssm_log_odds_mask_gathered = pssm_log_odds_mask[ar, t]
                probs_masked = probs*pssm_log_odds_mask_gathered
                probs_masked += probs * 0.001
                probs = probs_masked / torch.sum(probs_masked, dim=-1, keepdim=True)
            if omit_flag:
                omit_AA_mask_gathered = omit_AA_mask[ar, t]
                probs_masked = probs * (1.0 - omit_AA_mask_gathered)
                probs = probs_masked / torch.sum(probs_masked, dim=-1, keepdim=True)
            all_probs[ar, t] = (chain_mask_gathered[:, :, None] * probs[:, None, :]).float()[:, 0]
            return probs, chain_mask_gathered

        fused = bool(self.fused_draw) and device.type == "cuda" and self.graph_rng
        rng_seed, rng_off, ndraw, active_cache = slot["rng_seed"], slot["rng_off"], slot["ndraw"], slot["active_cache"]

        def active_vec(pattern):
            if pattern not in active_cache:
                active_cache[pattern] = torch.tensor([1 if (pattern[b] == 2 or pattern[b] is True) else 0 for b in range(K)], dtype=torch.int64, device=device)
            return active_cache[pattern]

        def draw(probs, S_t, pattern):
            if fused:
                _fused_draw_kernel[(K,)](probs, S_t, rng_seed, rng_off, ndraw, active_vec(pattern), B=B, BP=_pow2(B), A=21, AP=32, INC=self.draw_inc, F64=(probs.dtype == torch.float64))
                return S_t
            for b in range(K):
                if pattern[b] == 2 or pattern[b] is True:
                    S_t[b*B:(b+1)*B] = torch.multinomial(probs[b*B:(b+1)*B], 1, generator=gens[b])
            return S_t

        keep_cache = slot["keep_cache"]

        def keep_vec(pattern):
            if pattern not in keep_cache:
                sel = torch.tensor([pattern[b] == 0 for b in range(K)], dtype=torch.bool, device=device)
                keep_cache[pattern] = (~sel[row_of_bb]).to(all_probs.dtype)[:, None, None]
            return keep_cache[pattern]

        def unskip(t, pattern):
            """Undo step_core's updates for backbones where upstream would skip this step."""
            if not any(pattern[b] == 0 for b in range(K)):
                return
            keep = keep_vec(pattern)[:, 0]
            for l in range(nL):
                cur = h_V_stack[l + 1][ar, t]
                h_V_stack[l + 1][ar, t] = cur * keep.to(cur.dtype) * keep.to(cur.dtype).abs()
            cur = all_probs[ar, t]
            all_probs[ar, t] = cur.masked_fill(keep == 0, 0.0)

        def commit(t, S_t, chain_mask_gathered):
            S_true_gathered = S_true[ar, t][:, None]
            S_t = (S_t * chain_mask_gathered + S_true_gathered * (1.0 - chain_mask_gathered)).long()
            temp1 = model.W_s(S_t)
            h_S[ar, t] = temp1[:, 0]
            S[ar, t] = S_t[:, 0]
            return S_t

        if not self.graph_rng:
            for t_ in range(Lmax):
                t = dec_T[t_]
                if all_masked_t[t_]:
                    chain_mask_gathered = torch.gather(chain_mask, 1, t[:, None])
                    S_t = torch.gather(S_true, 1, t[:, None])
                else:
                    pattern = tuple(kind(b, t_) for b in range(K))
                    probs, chain_mask_gathered = step_core(t)
                    unskip(t, pattern)
                    S_t = torch.gather(S_true, 1, t[:, None]).clone()
                    S_t = draw(probs, S_t, pattern)
                commit(t, S_t, chain_mask_gathered)
            return {"S": S, "probs": all_probs, "decoding_order": decoding_order}

        patterns = []
        no_masked = not any(kind(b, t_) == 0 for b in range(K) for t_ in range(Ls[b]))
        for t_ in range(Lmax):
            if getattr(self, "single_graph", False) and no_masked:
                # Padding steps also draw, so the generator offsets are corrected after decoding.
                patterns.append(tuple(2 for _ in Ls))
            else:
                patterns.append(None if all_masked_t[t_] else tuple(kind(b, t_) for b in range(K)))
        t_static, step_idx, graphs = slot["t_static"], slot["step_idx"], slot["graphs"]
        self._step_graphs = graphs
        self._step_pool = slot["pool"]

        def build(pattern):
            t0 = time.time()
            # Warm-up consumes RNG and mutates state, so snapshot and restore it.
            snap_gen = [g.get_state() for g in gens]
            snap_nd = ndraw.clone()
            snap = [h_S.clone(), S.clone(), all_probs.clone()] + [h.clone() for h in h_V_stack[1:]]
            s = slot["stream"]
            s.wait_stream(torch.cuda.current_stream())
            keep_vec(pattern)  # Allocate the keep mask outside graph capture.
            n_warm = 0 if slot["warm_shape"] == (N, Lmax, Kn) else 2
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(n_warm):
                    torch.index_select(dec_T, 0, step_idx.reshape(1)).reshape(N)
                    t = dec_T[0].clone()
                    t_static.copy_(t)
                    probs, cmg = step_core(t_static)
                    unskip(t_static, pattern)
                    S_t = torch.gather(S_true, 1, t_static[:, None]).clone()
                    S_t = draw(probs, S_t, pattern)
                    commit(t_static, S_t, cmg)
            slot["warm_shape"] = (N, Lmax, Kn)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            for g_, st_ in zip(gens, snap_gen):
                g_.set_state(st_)
            ndraw.copy_(snap_nd)
            h_S.copy_(snap[0])
            S.copy_(snap[1])
            all_probs.copy_(snap[2])
            for h, hs in zip(h_V_stack[1:], snap[3 : 3 + nL]):
                h.copy_(hs)
            g = torch.cuda.CUDAGraph()
            if not fused:
                for b in range(K):
                    if pattern[b] == 2:
                        g.register_generator_state(gens[b])
            # Use this lane's pool, since another lane may have overwritten self._step_pool.
            with torch.no_grad(), torch.cuda.graph(g, pool=slot["pool"], stream=s):
                t_static.copy_(torch.index_select(dec_T, 0, step_idx.reshape(1)).reshape(N))
                probs, cmg = step_core(t_static)
                unskip(t_static, pattern)
                S_t = torch.gather(S_true, 1, t_static[:, None]).clone()
                S_t = draw(probs, S_t, pattern)
                commit(t_static, S_t, cmg)
                step_idx.add_(1)
            torch.cuda.synchronize()
            self.graph_stats["captures"] += 1
            self.graph_stats["capture_s"] += time.time() - t0
            return g

        off0 = [g.get_offset() for g in gens]
        if fused:
            for p_ in set(patterns) - {None}:
                active_vec(p_)  # Allocate all draw masks before any capture.
            assert all(o % 4 == 0 for o in off0), off0
            rng_off.copy_(torch.tensor(off0, dtype=torch.int64))
            ndraw.zero_()
        t_ = 0
        enq = 0
        while t_ < Lmax:
            p = patterns[t_]
            if p is None:
                t = dec_T[t_]
                commit(t, torch.gather(S_true, 1, t[:, None]), torch.gather(chain_mask, 1, t[:, None]))
                t_ += 1
                continue
            # Once this temperature has 4 * K graphs, run rare patterns eagerly so graphs don't exhaust GPU memory.
            if (p, T) not in graphs and sum(key[1] == T for key in graphs) >= 4 * K and patterns.count(p) < 8:
                t = dec_T[t_]
                probs, cmg = step_core(t)
                unskip(t, p)
                commit(t, draw(probs, torch.gather(S_true, 1, t[:, None]), p), cmg)
                t_ += 1
                continue
            if (p, T) not in graphs:  # The temperature is baked into the captured graph.
                step_idx.fill_(t_)
                graphs[(p, T)] = build(p)
            step_idx.fill_(t_)
            run_end = t_
            while run_end < Lmax and patterns[run_end] == p:
                run_end += 1
            g = graphs[(p, T)]
            for r_ in range(run_end - t_):
                g.replay()
                enq += 1
                if enq % self.DECODE_CHUNK == 0: yield  # Yield so the host can run other lanes.
            self.graph_stats["replays"] += run_end - t_
            t_ = run_end
        if fused or (getattr(self, "single_graph", False) and no_masked):
            # Set each generator to the offset upstream would have reached.
            step_inc = self.draw_inc
            if step_inc is None:
                gp = make_gen(device, 0)
                torch.multinomial(torch.full((B, 21), 1.0 / 21, device=device, dtype=probs_dtype), 1, generator=gp)
                step_inc = int(gp.get_offset())
            for b, (g, L) in enumerate(zip(gens, Ls)):
                n_draws = L - sum(1 for t_ in range(L) if masked_steps[b][t_])
                g.set_offset(off0[b] + n_draws * step_inc)
        return {"S": S, "probs": all_probs, "decoding_order": decoding_order}


def say(line):
    print("[proteinmpnn-opt] " + line, flush=True)


def stack_line():
    cuda, backends = torch.cuda.is_available(), torch.backends
    fields = dict(
        pid=os.getpid(),
        torch=torch.__version__,
        cuda=torch.version.cuda or "none",
        device=torch.cuda.get_device_name(0) if cuda else "cpu",
        cc="%d.%d" % torch.cuda.get_device_capability(0) if cuda else "none",
        tf32_matmul=backends.cuda.matmul.allow_tf32,
        cudnn_tf32=backends.cudnn.allow_tf32,
        f32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=backends.cudnn.benchmark,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "unset",
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG") or "unset",
    )
    return "STACK " + " ".join("%s=%s" % (name, str(value).replace(" ", "_")) for name, value in fields.items())


def main(lowmem_sites=()):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl_path", required=True); ap.add_argument("--chain_id_jsonl", required=True); ap.add_argument("--out_folder", required=True)
    ap.add_argument("--path_to_model_weights", default=os.path.join(MPNN_DIR, "soluble_model_weights")); ap.add_argument("--model_name", default="v_48_020")
    ap.add_argument("--seed", type=int, default=37, help="if set to 0, a random seed is picked")
    ap.add_argument("--sampling_temp", type=str, default="0.1", help="one or more sampling temperatures separated by spaces, e.g. '0.1 0.2'. Sequences are generated for each one")
    ap.add_argument("--num_seq_per_target", type=int, default=8); ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--omit_AA_jsonl", default="", help="same as in protein_mpnn_run.py"); ap.add_argument("--bias_AA_jsonl", default="", help="same as in protein_mpnn_run.py"); ap.add_argument("--bias_by_res_jsonl", default="", help="same as in protein_mpnn_run.py")
    ap.add_argument("--pssm_jsonl", default="", help="same as in protein_mpnn_run.py"); ap.add_argument("--pssm_multi", type=float, default=0.0, help="same as in protein_mpnn_run.py"); ap.add_argument("--pssm_threshold", type=float, default=0.0, help="same as in protein_mpnn_run.py")
    ap.add_argument("--pssm_log_odds_flag", type=int, default=0, help="same as in protein_mpnn_run.py"); ap.add_argument("--pssm_bias_flag", type=int, default=0, help="same as in protein_mpnn_run.py")
    ap.add_argument("--mode", default="stream", choices=["stream"], help="stream (the only choice) uses the same random numbers as a single run of protein_mpnn_run.py on the whole input")
    ap.add_argument("--bb_batch", type=int, default=1); ap.add_argument("--chunk_gemm", action="store_true")
    ap.add_argument("--sort_by_length", action="store_true", help="batch backbones of similar length together (doesn't change the results)")
    ap.add_argument("--max_length", type=int, default=200000)
    ap.add_argument("--cache_enc_ctx", action="store_true"); ap.add_argument("--graph_rng", action="store_true")
    ap.add_argument("--single_graph", action="store_true", help="with --graph_rng, use one CUDA graph for all decoding steps of a batch, and CUDA graphs for scoring")
    ap.add_argument("--fused_draw", action="store_true", help="with --graph_rng: the per-backbone draws of a decode step in one kernel that computes torch's own multinomial (Philox exponential + argmax) bit for bit; probed at start-up, CUDA + Triton")
    ap.add_argument("--analytic_offsets", action="store_true", help="calculate each backbone's position in the random number stream instead of repeating the draws")
    ap.add_argument("--hybrid_gemm", action="store_true", help="with --chunk_gemm, batch the decoder's largest matrix multiplications across backbones. Bit-identical to stock only if cuBLAS picks a batch-invariant kernel for those shapes on THIS device (true on H100/H200/B200, false on L40S in our sweep): guarded by an on-device probe at start-up: unless batched == chunked bitwise for every group size used the job runs without it")
    ap.add_argument("--stock_shape_enc", action="store_true", help="encode and score each backbone separately, without padding, so that the results match protein_mpnn_run.py exactly")
    ap.add_argument("--x_all", action="store_true", help="recommended; same as --chunk_gemm --cache_enc_ctx --graph_rng --single_graph --fused_draw --analytic_offsets --stock_shape_enc")
    ap.add_argument("--omit_AAs", default="X", help="same as in protein_mpnn_run.py"); ap.add_argument("--fixed_positions_jsonl", default="", help="same as in protein_mpnn_run.py")
    ap.add_argument("--save_score", type=int, default=0, help="1 saves scores to scores/<name>.npz (default: 0)")
    ap.add_argument("--save_probs", type=int, default=0, help="1 saves per-position probabilities to probs/<name>.npz (default: 0)")
    ap.add_argument("--inputs_ready", default="", help="wait until this file exists before reading --jsonl_path, so that the model can load while the inputs are being parsed")
    args = ap.parse_args()
    verbose = os.environ.get("MODEL_OPT_VERBOSE") == "1"
    # kit_run.py matches this message to fall back to upstream's script.
    if os.environ.get("MPNN_SITE_HOOK") and torch_is_changed():
        sys.exit(
            "exact mode can't speed up this run because other code, such as %s, has modified torch"
            % os.environ["MPNN_SITE_HOOK"]
        )
    # --hybrid_gemm stays out of --x_all because it is device-dependent and gated by a start-up probe.
    if args.x_all:
        args.chunk_gemm = args.cache_enc_ctx = args.graph_rng = args.single_graph = args.fused_draw = (
            args.analytic_offsets
        ) = args.stock_shape_enc = True
    if args.bb_batch > 1:  # Batches match upstream only with these options.
        args.chunk_gemm = args.stock_shape_enc = True
    if not torch.cuda.is_available():
        args.graph_rng = args.single_graph = args.fused_draw = False
        say("NOTE running on the CPU, because PyTorch found no usable GPU")
    # Seed 0 draws a random seed, as in protein_mpnn_run.py.
    seed = args.seed if args.seed else int(np.random.randint(0, high=999, size=1, dtype=int)[0])
    if seed != args.seed:
        print(
            "seed: picked %d at random. To reproduce a design, set --seed to the seed in its FASTA header" % seed,
            flush=True,
        )
    NUM_BATCHES = args.num_seq_per_target // args.batch_size  # Batches per temperature, as in protein_mpnn_run.py.
    temperatures = [float(item) for item in args.sampling_temp.split()]  # Parsed as in protein_mpnn_run.py.
    if NUM_BATCHES < 1:
        print(
            "inputs: --num_seq_per_target %d is less than --batch_size %d, so nothing would be designed. "
            "Use a smaller --batch_size" % (args.num_seq_per_target, args.batch_size),
            flush=True,
        )
        sys.exit(2)
    rounds = [(temp, j) for temp in temperatures for j in range(NUM_BATCHES)]
    seqs_per_item = len(rounds) * args.batch_size
    Worker.OMIT_AAS = args.omit_AAs
    global FIXED_POSITIONS_DICT, OMIT_AA_DICT, BIAS_BY_RES_DICT, PSSM_DICT
    # Follow protein_mpnn_run.py's one rule for all jsonl dictionaries: skip missing files.
    FIXED_POSITIONS_DICT = load_jsonl_dict(args.fixed_positions_jsonl, option="fixed_positions_jsonl")
    OMIT_AA_DICT = load_jsonl_dict(args.omit_AA_jsonl, option="omit_AA_jsonl")
    BIAS_BY_RES_DICT = load_jsonl_dict(args.bias_by_res_jsonl, option="bias_by_res_jsonl")
    PSSM_DICT = load_jsonl_dict(args.pssm_jsonl, merge=True, option="pssm_jsonl")
    bias_AA_dict = load_jsonl_dict(args.bias_AA_jsonl, option="bias_AA_jsonl")
    bias_AAs_np = np.zeros(len(ALPHABET))  # Follows protein_mpnn_run.py: bias_AAs_np from --bias_AA_jsonl.
    if bias_AA_dict:
        for n, AA in enumerate(ALPHABET):
            if AA in list(bias_AA_dict.keys()):
                bias_AAs_np[n] = bias_AA_dict[AA]
    Worker.BIAS_AAS_NP = bias_AAs_np
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    T = {}
    torch.manual_seed(seed)  # Seed CPU and CUDA generators before model construction, as upstream does.
    t0 = time.time()
    model, ck = load_model(os.path.join(args.path_to_model_weights, "") + args.model_name + ".pt", device)
    sync()
    T["t_model_load_s"] = time.time() - t0
    global BASE_CPU_STATE
    BASE_CPU_STATE = torch.get_rng_state() if device.type != "cuda" else None
    w = Worker(
        model,
        device,
        temperatures[0],
        seed,
        chunk_gemm=args.chunk_gemm,
        cache_enc_ctx=args.cache_enc_ctx,
        graph_rng=args.graph_rng,
    )
    w.rounds = rounds
    w.pssm_multi, w.pssm_threshold, w.pssm_log_odds_flag, w.pssm_bias_flag = (
        args.pssm_multi,
        args.pssm_threshold,
        bool(args.pssm_log_odds_flag),
        bool(args.pssm_bias_flag),
    )
    w.fused_draw = bool(args.fused_draw)
    w.save_score, w.save_probs = bool(args.save_score), bool(args.save_probs)
    w.single_graph, w.analytic_offsets, w.hybrid_gemm, w.stock_shape_enc = (
        args.single_graph,
        args.analytic_offsets,
        args.hybrid_gemm,
        args.stock_shape_enc,
    )
    w.model_name = args.model_name
    T["fused_draw_probe"] = w.decide_fused_draw(args.batch_size, requested=bool(args.fused_draw), dtype=torch.promote_types(torch.float32, w.constant_bias.dtype))
    if args.fused_draw and not w.fused_draw:
        T["refused"] = "fused_draw: " + ("PROBE FAIL" if HAVE_TRITON else "triton unavailable")
        print(
            "fused_draw: REFUSED -> batched sampling failed its test. Check that gcc, the Python "
            "headers and the package versions in environment/requirements-mpnn.lock are installed",
            flush=True,
        )
        print(json.dumps(T))
        sys.exit(3)
    if args.inputs_ready:
        t0 = time.time()
        while not os.path.exists(args.inputs_ready):
            if time.time() - t0 > 1800:
                print(
                    "inputs: timed out after waiting 30 minutes for the parsed inputs "
                    "(--inputs_ready %s was not created)" % args.inputs_ready,
                    flush=True,
                )
                sys.exit(2)
            time.sleep(0.005)
        T["t_inputs_wait_s"] = time.time() - t0
    t0 = time.time()
    entries = [json.loads(l) for l in open(args.jsonl_path)]
    ds = StructureDatasetPDB(entries, truncate=None, max_length=args.max_length, verbose=False)
    T["t_dataset_s"] = time.time() - t0
    chain_id_dict = load_jsonl_dict(args.chain_id_jsonl, option="chain_id_jsonl")
    proteins = list(ds)
    if len(proteins) < len(entries):
        print(
            "inputs: skipped %d of %d backbones because they exceed --max_length %d or have a "
            "letter that isn't in '%s-'" % (len(entries) - len(proteins), len(entries), args.max_length, ALPHABET),
            flush=True,
        )
    if args.mode == "stream":
        # RNG offsets follow dataset order, not processing order.
        t0 = time.time()
        offs = {}
        o = 0
        prev = []
        for p in proteins:
            f = featurize_one(p, device, chain_id_dict)
            w.feats[p["name"]] = f
            L = int(f[0].shape[1])
            if not bool((f[2][0] != 0).all()):
                # This unused randn advances the generator past upstream's first draw for this protein.
                g1 = make_gen(device, seed, o if device.type == "cuda" else list(prev), args.batch_size)
                torch.randn((args.batch_size, L), device=device, generator=g1)
                n_draws = w.n_draws_stock(f, args.batch_size, g1, len(rounds))
            else:
                n_draws = [L] * len(rounds)
            if device.type == "cuda":
                offs[p["name"]] = o
                o += w.consumption(L, n_draws, args.batch_size)
            else:
                offs[p["name"]] = list(prev)
            prev.append((L, n_draws))
        w.offsets = offs
        T["t_offsets_s"] = time.time() - t0
        T["stream_total_offset"] = o
    order = list(range(len(proteins)))
    if args.sort_by_length:
        order.sort(key=lambda i: len(proteins[i]["seq"]))
    os.makedirs(args.out_folder, exist_ok=True)
    batches = plan_batches(order, [len(p["seq"]) for p in proteins], args.bb_batch, int(ck["num_edges"]))
    n_short = sum(1 for p in proteins if len(p["seq"]) < ck["num_edges"])
    if n_short and args.bb_batch > 1:
        print("bb_batch: %d backbone(s) shorter than %d residues will run one at a time; the other %d will be batched" % (n_short, ck["num_edges"], len(proteins) - n_short), flush=True)
    T["short_backbones"] = n_short
    Ks = [len(b) for b in batches]
    T["hybrid_gemm_probe"] = w.decide_hybrid(
        args.batch_size, Ks, int(ck["num_edges"]), requested=bool(args.hybrid_gemm and args.chunk_gemm)
    )
    t_run0 = time.time()
    done = 0
    if verbose:
        say(stack_line())
    for fin in w.run_pipelined([[proteins[j] for j in bi] for bi in batches], chain_id_dict, args.out_folder, args.batch_size):
        details = (
            " batch_items=%d reserved_gib=%.3f" % (fin["n"], torch.cuda.max_memory_reserved() / 2**30)
            if verbose
            else ""
        )
        for number, name in enumerate(fin["names"], done + 1):
            say("Finished %s (%d of %d)%s" % (name, number, len(proteins), details))
        done += fin["n"]
    w.release_step_graphs()
    sync()
    T["t_run_s"] = time.time() - t_run0
    T["n_backbones"] = done
    T["n_seqs"] = done * seqs_per_item
    T.update(
        {
            "timers": w.timers,
            "mode": args.mode,
            "bb_batch": args.bb_batch,
            "seed": seed,
            "seed_requested": args.seed,
            "temperatures": temperatures,
            "num_batches": NUM_BATCHES,
            "num_seq_per_target": args.num_seq_per_target,
            "batch_size": args.batch_size,
            "save_score": args.save_score,
            "save_probs": args.save_probs,
            "chunk_gemm": args.chunk_gemm,
            "cache_enc_ctx": args.cache_enc_ctx,
            "graph_rng": args.graph_rng,
            "single_graph": args.single_graph,
            "fused_draw": args.fused_draw,
            "analytic_offsets": args.analytic_offsets,
            "hybrid_gemm": args.hybrid_gemm,
            "hybrid_gemm_active": bool(w.hybrid_active),
            "stock_shape_enc": args.stock_shape_enc,
            "graph_stats": w.graph_stats,
        }
    )
    if lowmem_sites:
        T.update(
            {
                "lowmem": True,
                "lowmem_sites": lowmem_sites,
                "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3)
                if torch.cuda.is_available()
                else None,
            }
        )
    n_fa = len([f for f in os.listdir(os.path.join(args.out_folder, "seqs")) if f.endswith(".fa")])
    T["n_fa"] = n_fa
    T["expected_fa"] = len(proteins)
    with open(os.path.join(args.out_folder, "worker_timing.json"), "w") as fh:
        json.dump(T, fh, indent=1)
    print(json.dumps(T))


if __name__ == "__main__":
    main()
