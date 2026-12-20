"""Tests that low-memory ProteinMPNN matches upstream bit for bit on CPU."""

import importlib.util
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

from proteinmpnn_opt import lowmem, modes, stack, stage

KIT = stack.kit_home()
WORKER = os.path.join(KIT, modes.WORKER_DIR, modes.WORKER)
STOCK_UTILS = os.path.join(stack.tree_home(), "stock", "src", "protein_mpnn_utils.py")


def _read(p):
    with open(p, encoding="utf-8") as fh:
        return fh.read()


class TestWorkerTransform(unittest.TestCase):
    def test_staged_script_includes_lowmem(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = _read(stage.stage_base(tmp)["worker_lowmem"])
        self.assertTrue(script.startswith(_read(lowmem.__file__)))
        compile(script, stage.LOWMEM_WORKER, "exec")

    def test_changed_mask_code_is_refused(self):
        block = "\n".join(lowmem.DENSE_MASK_UPSTREAM) + "\n"
        self.assertEqual(lowmem.replace_dense_mask(block), lowmem.MASK_CALL + "\n")
        for changed in (block.replace("triu", "tril"), block + block):
            with self.assertRaises(ValueError):
                lowmem.replace_dense_mask(changed)

    def test_upstream_forward_and_sample_transform(self):
        utils = _read(STOCK_UTILS)
        body = utils.split("class ProteinMPNN", 1)[1]
        fwd = body.split("    def forward", 1)[1].split("\n    def ", 1)[0]
        smp = body.split("    def sample", 1)[1].split("\n    def ", 1)[0]
        for part in (fwd, smp):
            out = lowmem.replace_dense_mask(part, lowmem.DENSE_MASK_UPSTREAM, expect=1)
            self.assertIn(lowmem.MASK_CALL, out)
            self.assertNotIn(lowmem.DENSE_MASK_UPSTREAM[1], out)

    def test_sites_named(self):
        self.assertEqual(
            tuple(lowmem.SITES),
            (
                "ProteinFeatures._dist",
                "ProteinFeatures._get_rbf",
                "ProteinFeatures.forward",
                "ProteinMPNN.forward",
                "ProteinMPNN.sample",
            ),
        )
        self.assertEqual(modes.KIT_MODES["exact"].get("transform"), modes.LOWMEM)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
class TestWorkerOnCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp)
        torch.manual_seed(1)
        model = runpy.run_path(STOCK_UTILS)["ProteinMPNN"](
            num_letters=21, node_features=128, edge_features=128, hidden_dim=128
        )
        torch.save({"num_edges": 8, "model_state_dict": model.state_dict()}, os.path.join(cls.tmp, "v_48_020.pt"))
        with open(os.path.join(cls.tmp, "parsed.jsonl"), "w") as fh:
            for name, L in (("a", 12), ("b", 15), ("c", 16)):
                coords = {atom + "_chain_A": (torch.randn(L, 3) * 9).tolist() for atom in ("N", "CA", "C", "O")}
                print(
                    json.dumps(
                        {
                            "name": name,
                            "seq": "A" * L,
                            "seq_chain_A": "A" * L,
                            "coords_chain_A": coords,
                            "num_of_chains": 1,
                        }
                    ),
                    file=fh,
                )
        with open(os.path.join(cls.tmp, "protein_mpnn_utils.py"), "w") as fh:
            fh.write("raise ImportError('exact mode must import the model from stock/src, not MPNN_DIR')\n")
        cls.direct = cls._run([WORKER], MPNN_DIR=os.path.dirname(STOCK_UTILS), MODEL_OPT_VERBOSE="")
        # Disable torch.einsum so the run fails if any dense mask is still built.
        no_einsum = (
            "import runpy, sys, torch; torch.einsum = None; runpy.run_path(sys.argv.pop(1), run_name='__main__')"
        )
        cls.staged = cls._run(
            ["-c", no_einsum, stage.stage_base(cls.tmp)["worker_lowmem"]], MPNN_DIR=cls.tmp, MODEL_OPT_VERBOSE="1"
        )

    @classmethod
    def _run(cls, script, **env):
        out = tempfile.mkdtemp(dir=cls.tmp)
        argv = [
            "--jsonl_path", os.path.join(cls.tmp, "parsed.jsonl"), "--chain_id_jsonl", "", "--out_folder", out,
            "--path_to_model_weights", cls.tmp,
        ]
        argv += modes.resolve("exact", "vanilla", bb_batch=2).flags
        env = dict(stack.kit_env(), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", **env)
        r = subprocess.run([sys.executable, *script, *argv], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        fasta = [_read(os.path.join(out, "seqs", name + ".fa")) for name in "abc"]
        return {"fasta": fasta, "record": json.loads(_read(os.path.join(out, "worker_timing.json"))), "log": r.stdout}

    def test_results_are_the_same(self):
        self.assertEqual([text.count(">") for text in self.direct["fasta"]], [9, 9, 9])
        self.assertEqual(self.staged["fasta"], self.direct["fasta"])

    def test_record_says_whether_lowmem_ran(self):
        self.assertNotIn("lowmem", self.direct["record"])
        self.assertIs(self.staged["record"]["lowmem"], True)
        self.assertEqual(
            self.staged["record"]["lowmem_sites"], [*lowmem.SITES, "Worker.decoder_scores", "Worker.sample"]
        )
        self.assertIsNone(self.staged["record"]["peak_alloc_GB"])

    def test_log(self):
        self.assertEqual(self.staged["log"].count("] STACK "), 1)
        self.assertRegex(self.staged["log"], r"\] STACK pid=\d+ torch=\S+ cuda=\S+ device=cpu cc=none tf32_matmul=")
        self.assertIn("] Finished c (3 of 3) batch_items=1 reserved_gib=0.000\n", self.staged["log"])
        prefix = "[proteinmpnn-opt] "
        self.assertEqual(
            [ln[len(prefix) :] for ln in self.direct["log"].splitlines() if ln.startswith(prefix)],
            [
                "NOTE running on the CPU, because PyTorch found no usable GPU",
                "Finished a (1 of 3)",
                "Finished b (2 of 3)",
                "Finished c (3 of 3)",
            ],
        )


class TestMaskArithmetic(unittest.TestCase):
    def test_mask_attend_equals_the_dense_form(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not importable")
        g = torch.Generator().manual_seed(3)
        for B, L, K in ((1, 7, 3), (3, 50, 48), (2, 64, 17)):
            decoding_order = torch.stack([torch.randperm(L, generator=g) for _ in range(B)])
            E_idx = torch.randint(0, L, (B, L, min(K, L)), generator=g)
            mask_size = L
            permutation_matrix_reverse = torch.nn.functional.one_hot(decoding_order, num_classes=mask_size).float()
            order_mask_backward = torch.einsum(
                'ij, biq, bjp->bqp',
                (1 - torch.triu(torch.ones(mask_size, mask_size))),
                permutation_matrix_reverse,
                permutation_matrix_reverse,
            )
            dense = torch.gather(order_mask_backward, 2, E_idx).unsqueeze(-1)
            self.assertTrue(torch.equal(lowmem.mask_attend(decoding_order, E_idx), dense), (B, L, K))


class TestInstallAgainstDense(unittest.TestCase):
    @staticmethod
    def _utils(tag):
        spec = importlib.util.spec_from_file_location(f"protein_mpnn_utils_{tag}", STOCK_UTILS)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_multi_slab_install_equals_dense(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not importable")
        # With several threads, PyTorch's first call in a process can give a different result.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        dense_u, lm_u = self._utils("dense"), self._utils("lowmem")
        B, L, k = 2, 37, 8
        chunk = 5 * B * L  # 5 rows per chunk, so 8 chunks with the last one partial.
        self.assertEqual(lowmem.install(lm_u, chunk_elems=chunk), list(lowmem.SITES))
        self.assertLess(max(1, int(chunk // (B * L))), L)
        g = torch.Generator().manual_seed(11)
        kw = dict(
            num_letters=21,
            node_features=32,
            edge_features=32,
            hidden_dim=32,
            num_encoder_layers=1,
            num_decoder_layers=1,
            vocab=21,
            k_neighbors=k,
            augment_eps=0.0,
            dropout=0.0,
        )
        torch.manual_seed(1)
        dense = dense_u.ProteinMPNN(**kw).eval()
        lm = lm_u.ProteinMPNN(**kw).eval()
        lm.load_state_dict(dense.state_dict())
        X = torch.randn(B, L, 4, 3, generator=g) * 1.5 + torch.arange(L, dtype=torch.float32)[
            None, :, None, None
        ] * torch.tensor([3.8, 0.0, 0.0])
        mask = torch.ones(B, L)
        mask[1, -3:] = 0.0
        S = torch.randint(0, 21, (B, L), generator=g)
        chain_M = torch.ones(B, L)
        chain_M_pos = torch.ones(B, L)
        residue_idx = torch.arange(L)[None, :].repeat(B, 1)
        residue_idx[:, 20:] += 100
        chain_encoding_all = torch.ones(B, L, dtype=torch.long)
        chain_encoding_all[:, 20:] = 2
        randn = torch.randn(B, L, generator=g)
        with torch.no_grad():
            E_d, Ei_d = dense.features(X, mask, residue_idx, chain_encoding_all)
            E_l, Ei_l = lm.features(X, mask, residue_idx, chain_encoding_all)
            self.assertTrue(torch.equal(Ei_d, Ei_l))
            self.assertTrue(torch.equal(E_d, E_l))
            lp_d = dense(X, S, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn)
            lp_l = lm(X, S, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn)
            self.assertTrue(torch.equal(lp_d, lp_l))
            zeros21 = torch.zeros(B, L, 21)
            skw = dict(
                mask=mask,
                temperature=0.1,
                omit_AAs_np=(torch.arange(21) == 20).numpy().astype("float32"),
                bias_AAs_np=torch.zeros(21).numpy(),
                chain_M_pos=chain_M_pos,
                omit_AA_mask=zeros21,
                pssm_coef=torch.zeros(B, L),
                pssm_bias=zeros21,
                pssm_multi=0.0,
                pssm_log_odds_flag=False,
                pssm_log_odds_mask=torch.ones(B, L, 21),
                pssm_bias_flag=False,
                bias_by_res=zeros21,
            )
            torch.manual_seed(5)
            sd = dense.sample(X, randn, S, chain_M, chain_encoding_all, residue_idx, **skw)
            torch.manual_seed(5)
            sl = lm.sample(X, randn, S, chain_M, chain_encoding_all, residue_idx, **skw)
            for key in ("S", "probs", "decoding_order"):
                self.assertTrue(torch.equal(sd[key], sl[key]), key)


if __name__ == "__main__":
    unittest.main()
