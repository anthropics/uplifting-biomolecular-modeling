"""Static checks on the source of the `exact` mode's worker.

Upstream's code that turns the decoding order into the attention masks lives in `Worker.order_masks`.
"""

import ast
import os
import re
import unittest

from proteinmpnn_opt import modes, stack
from proteinmpnn_opt.tests import code_of

WORKER = os.path.join(stack.kit_home(), modes.WORKER_DIR, "addon", "mpnn_worker2.py")


def _definitions():
    """Return the worker's top-level functions and classes by name, and its source."""
    src = open(WORKER, encoding="utf-8").read()
    return {n.name: n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}, src


def _methods():
    defs, src = _definitions()
    return {n.name: code_of(ast.unparse(n)) for n in defs["Worker"].body if isinstance(n, ast.FunctionDef)}, code_of(
        src
    )


class TestDecodeContext(unittest.TestCase):
    def test_sampling_never_builds_the_all_positions_context(self):
        m, _ = _methods()
        for name in ("sample", "decode_loop"):
            body = m[name]
            for dense in ("h_EXV_encoder_fw", "h_EX_encoder", "h_EXV_encoder"):
                self.assertIsNone(
                    re.search(r"(?m)^\s*%s\s*=" % dense, body),
                    f"Worker.{name} assigns {dense!r} (the all-positions context)",
                )
            self.assertNotIn("h_EXV_encoder_fw[", body)
        self.assertIn(code_of("mask_bw, mask_fw = self.order_masks(decoding_order, E_idx, mask)"), m["sample"])
        loop = m["decode_loop"]
        self.assertIn('"zeros_EX": torch.zeros((N, 1, Kn, H)', loop)  # One position, not L.
        self.assertIn(
            "h_EXV_encoder_t = mask_fw_t * cat_neighbors_nodes(h_V_enc, torch.cat([h_E_t, zeros_EX], -1), E_idx_t)",
            loop,
        )

    def test_order_masks_carries_the_three_stock_statements(self):
        m, _ = _methods()
        dense = code_of(ast.unparse(_definitions()[0]["decoding_order_mask"]))
        for stmt in (
            'permutation_matrix_reverse = F.one_hot(decoding_order, num_classes=mask_size).float()',
            'torch.einsum("ij, biq, bjp->bqp"',
            'return torch.gather(order_mask_backward, 2, E_idx).unsqueeze(-1)',
        ):
            self.assertIn(stmt, dense)
        for stmt in (
            'mask_attend = decoding_order_mask(decoding_order, E_idx)',
            'mask_bw = mask_1D * mask_attend',
            'mask_fw = mask_1D * (1. - mask_attend)',
            'return mask_bw, mask_fw',
        ):
            self.assertIn(code_of(stmt), m["order_masks"])

    def test_the_batch_context_owns_its_encoder_outputs(self):
        m, _ = _methods()
        nat, fin, ent = m["native"], m["finalize"], m["_enter"]
        self.assertIn("self.encode(X, mask, residue_idx, chain_encoding_all, B, K)", nat)
        self.assertIn(code_of('c["enc_key"], c["enc"] = self._enc_cache_key, self._enc_cache_val'), nat)
        self.assertLess(nat.index("self.encode(X, mask"), nat.index("log_probs_nat = self.forward_scores("))
        self.assertIn(code_of('self._enc_cache_key, self._enc_cache_val = c.get("enc_key"), c.get("enc")'), ent)
        for stage_ in ("native", "advance", "rescore"):
            self.assertIn("self._enter(c)", m[stage_])
        self.assertIn(
            code_of('if self._enc_cache_key == c.get("enc_key"): self._enc_cache_key = self._enc_cache_val = None'), fin
        )
        self.assertIn("if self.scores_per_backbone(K):", m["forward_scores"])
        self.assertIn(
            code_of("h_V_all, h_E_all, E_idx_all = self.encode(X, mask, residue_idx, chain_encoding_all, B, K)"),
            m["forward_scores"],
        )
        self.assertIn("torch.cuda.empty_cache()", m["release_step_graphs"])
        self.assertNotIn("empty_cache", m["decode_loop"])

    def test_stages_are_ordered_by_their_own_events(self):
        m, src = _methods()
        self.assertIn('sD.wait_event(c["ev_enc"])', m["_decode_steps"])
        self.assertNotIn("wait_stream", m["_decode_steps"])
        self.assertIn(
            code_of('self.sR.wait_event(c["ev_sample"][1]); self.sR.wait_event(c["ev_native"][1])'), m["rescore"]
        )
        self.assertNotIn("wait_stream", m["rescore"])
        self.assertIn('c["ev_rescore"][1].synchronize()', m["finalize"])
        for stage_ in ("prep", "native", "decode", "_decode_steps", "advance", "rescore"):
            self.assertNotIn("synchronize()", m[stage_])
            self.assertNotIn(".cpu()", m[stage_])
            self.assertNotIn(".item()", m[stage_])
        self.assertIn("torch.cuda.Stream(device=device, priority=hi) for _ in range(self.lanes)", src)

    def test_the_pipelined_loop_and_the_first_batch_alone(self):
        m, src = _methods()
        rp = m["run_pipelined"]
        self.assertIn("yield self.run_batch(batches[0], chain_id_dict, out_dir, B)", rp)
        self.assertIn("while todo and len(live) < self.lanes:", rp)
        self.assertIn(
            "live.append(self.decode(self.native(self.prep(todo.pop(0), chain_id_dict, B, lane)), keep=True))", rp
        )
        self.assertIn("if not self.advance(c):", rp)
        self.assertIn("waiting.append(self.rescore(c))", rp)
        self.assertIn('while waiting and (not live or waiting[0]["ev_rescore"][1].query()):', rp)
        self.assertIn("if self.sN is None:", rp)
        self.assertIn(code_of("while self.advance(c): pass"), m["run_batch"])
        self.assertIn(
            'for fin in w.run_pipelined([[proteins[j] for j in bi] for bi in batches], chain_id_dict, '
            'args.out_folder, args.batch_size):',
            src,
        )
        self.assertIn("\nw.release_step_graphs()\n", src)

    def test_decode_slot_and_scoring_graphs_are_reused_by_shape(self):
        m, _ = _methods()
        loop, sf, rel = m["decode_loop"], m["scoring_forward"], m["release_step_graphs"]
        self.assertIn('key = (K, B, Lmax)', loop)
        self.assertIn('if slot is None or slot["key"] != key:', loop)
        self.assertIn('slot[nm].copy_(src)', loop)
        self.assertIn(code_of('slot["all_probs"].zero_(); slot["h_S"].zero_(); slot["S"].zero_()'), loop)
        self.assertIn(code_of('t_static, step_idx, graphs = slot["t_static"], slot["step_idx"], slot["graphs"]'), loop)
        self.assertIn('self.release_step_graphs((K, B, Lmax), lane=c["lane"])', m["_decode_steps"])
        self.assertIn('if slot is None or (key is not None and slot["key"] == key):', rel)
        self.assertIn("slot = self._slots[self._lane]", loop)
        self.assertIn(code_of("if enq % self.DECODE_CHUNK == 0: yield"), loop)
        self.assertIn('if sl is None:', sf)
        self.assertIn('slots[key] = {"seen": 1}', sf)
        self.assertIn("dst.copy_(src)", sf)
        self.assertIn('sl["graph"].replay()', sf)
        self.assertIn("return self.decoder_scores(hVb, hEb, Ib, Sb, maskb, chain_Mb, randnb", sf)
        self.assertIn("out[rows, :L] = lp", m["forward_scores"])

    def test_generators_persist_per_slot_and_are_reseeded_per_backbone(self):
        m, _ = _methods()
        g = m["gen_for"]
        self.assertIn(code_of("g.manual_seed(self.seed); g.set_offset(offset)"), g)
        self.assertIn("return make_gen(self.device, self.seed, offset, B)", g)
        self.assertIn(
            'gens = [self.gen_for(c["lane"], b, self.offsets[proteins[b]["name"]], B) for b in range(K)]', m["prep"]
        )

    def test_encode_writes_each_backbone_into_the_batch_outputs_in_place(self):
        m, _ = _methods()
        enc = m["encode"]
        self.assertNotIn("torch.cat(hE_l", enc)
        self.assertNotIn("hE_l.append", enc)
        self.assertIn(code_of("h_V_all[rows, :L] = hV; h_E_all[rows, :L] = hE; E_idx_all[rows, :L] = Ib"), enc)

    def test_fused_draw_is_probed_and_all_or_refuse(self):
        m, src = _methods()
        self.assertIn(
            "def _fused_draw_kernel(probs_ptr, out_ptr, seed_ptr, off_ptr, ndraw_ptr, active_ptr, B: tl.constexpr, "
            "BP: tl.constexpr, A: tl.constexpr, AP: tl.constexpr, INC: tl.constexpr, F64: tl.constexpr):",
            src,
        )
        for piece in (
            "_tl_libdevice.fast_logf(u32)",
            "_tl_libdevice.log(u)",
            code_of("zz = c0.to(tl.uint64) ^ (c1.to(tl.uint64) << 21)"),
            "idx = tl.argmax(w, axis=1)",
            "for _ in range(10):",
        ):
            # curand's uniform (float | double), aten's transform, Philox4x32-10, leftmost argmax
            self.assertIn(piece, src)
        probe = m["decide_fused_draw"]
        self.assertIn(code_of("torch.multinomial(probs[b*B:(b+1)*B], 1, generator=gens[b])"), probe)
        self.assertIn("bad = int((ref != out).any(dim=1).sum().item())", probe)
        self.assertIn("self.fused_draw = ok", probe)
        main = src[src.index("def main(") :]
        self.assertIn(
            'T["fused_draw_probe"] = w.decide_fused_draw(args.batch_size, requested=bool(args.fused_draw), '
            'dtype=torch.promote_types(torch.float32, w.constant_bias.dtype))',
            main,
        )
        self.assertIn('T["refused"] = "fused_draw: " + ("PROBE FAIL" if HAVE_TRITON else "triton unavailable")', main)
        self.assertLess(main.index('T["refused"] = "fused_draw: "'), main.index("t_run0 = time.time()"))
        order = [
            main.index(x)
            for x in (
                " = load_model(",
                'T["fused_draw_probe"] = w.decide_fused_draw(',
                "while not os.path.exists(args.inputs_ready):",
                "ds = StructureDatasetPDB(",
                'T["hybrid_gemm_probe"] = w.decide_hybrid(',
                "t_run0 = time.time()",
            )
        ]
        self.assertEqual(order, sorted(order))
        loop = m["decode_loop"]
        self.assertIn(
            code_of(
                "_fused_draw_kernel[(K,)](probs, S_t, rng_seed, rng_off, ndraw, active_vec(pattern), B=B, "
                "BP=_pow2(B), A=21, AP=32, INC=self.draw_inc, F64=(probs.dtype == torch.float64))"
            ),
            loop,
        )
        self.assertIn(code_of("S_t[b*B:(b+1)*B] = torch.multinomial(probs[b*B:(b+1)*B], 1, generator=gens[b])"), loop)
        self.assertIn("rows = tl.arange(0, BP)[:, None]", src)
        self.assertIn("valid = (cols < A) & (rows < B)", src)
        # warm-up restores the draw counter; no generator registration for the fused graphs
        self.assertIn("ndraw.copy_(snap_nd)", loop)
        self.assertIn("if not fused:", loop)
        self.assertIn("g.set_offset(off0[b] + n_draws * step_inc)", loop)

    def test_native_record_follows_stocks_per_round_condition(self):
        """Check that the native record is written where protein_mpnn_run.py's round loop writes it."""
        m, src = _methods()
        fn = _definitions()[0]["native_header_due"]
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "native_header_due", "exec"), ns)
        due = ns["native_header_due"]

        def headers(temps, num_batches):
            rounds = [(t, j) for t in temps for j in range(num_batches)]
            return sum(due(t, j, rounds[0][0]) for t, j in rounds)

        self.assertEqual(
            [
                headers([0.1], 1),
                headers([0.1], 3),
                headers([0.1, 0.2], 2),
                headers([0.1, 0.1], 1),
                headers([0.2, 0.1, 0.2], 2),
            ],
            [1, 1, 1, 2, 2],
        )
        fin = m["finalize"]
        self.assertIn("if native_header_due(T, j, self.rounds[0][0]):", fin)
        self.assertLess(fin.index("native_header_due(T, j"), fin.index("for b_ix in range(B):"))
        main = src[src.index("def main(") :]
        # Every JSONL option follows protein_mpnn_run.py's loading logic.
        for opt in (
            "fixed_positions_jsonl",
            "omit_AA_jsonl",
            "bias_by_res_jsonl",
            "pssm_jsonl",
            "bias_AA_jsonl",
            "chain_id_jsonl",
        ):
            self.assertRegex(main, r"load_jsonl_dict\(args\.%s\b" % opt)
        self.assertNotIn("splitlines()[0]", main)

    def test_every_tensor_the_step_graphs_touch_is_the_slots(self):
        """Check that reused decode-step CUDA graphs touch no tensors allocated per call."""
        m, src = _methods()
        loop = m["decode_loop"]
        self.assertIn('"ar": torch.arange(N, device=device)}', loop)
        self.assertIn('ar = slot["ar"]', loop)
        body = loop[loop.index("def step_core(t):") : loop.index("def build(pattern):")]
        for name in (
            "E_idx", "h_E", "S_true", "chain_mask", "mask", "bias_by_res", "mask_bw", "mask_fw", "h_V_stack",
            "all_probs", "h_S", "S", "zeros_EX", "ar",
        ):
            self.assertRegex(loop, r'(?m)^\(?(?:\w+, )*%s(?:, \w+)*\)? = .*slot\[' % name, name)
        setup = loop[: loop.index("def step_core(t):")]
        per_call = [l.strip() for l in setup.splitlines() if "device=device)" in l and "slot" not in l and '"' not in l]
        self.assertEqual(per_call, ["row_of_bb = torch.arange(N, device=device) // B"], per_call)
        graph_body = loop[
            loop.index("with torch.no_grad(), torch.cuda.graph(g, pool=") : loop.index(
                "torch.cuda.synchronize()", loop.index("with torch.no_grad(), torch.cuda.graph(g, pool=")
            )
        ]
        self.assertNotIn("row_of_bb", graph_body)
        self.assertNotIn("torch.arange(", graph_body)
        self.assertNotIn("torch.tensor(", graph_body)
        kv = (
            loop[loop.index("def keep_vec(pattern):") : loop.index("def commit(")]
            if loop.index("def keep_vec(pattern):") < loop.index("def commit(")
            else loop[loop.index("def keep_vec(pattern):") :]
        )
        self.assertIn("keep_cache[pattern] = (~sel[row_of_bb])", kv)


if __name__ == "__main__":
    unittest.main()
