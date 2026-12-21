"""Test that `ef2_w4` picks kernel configs by compute capability."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "forward", "fast_inference", "driver")


def _w4():
    try:
        import torch  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise unittest.SkipTest(f"torch not importable: {e!r}")
    sys.path.insert(0, DRIVER_DIR)
    try:
        import ef2_w4
    except Exception as e:  # noqa: BLE001
        raise unittest.SkipTest(f"ef2_w4 not importable here: {e!r}")
    return ef2_w4


class TestCcKeyedRows(unittest.TestCase):
    def setUp(self):
        self.w4 = _w4()
        self.saved = dict(self.w4._DEV)
        import torch

        self._avail = torch.cuda.is_available
        torch.cuda.is_available = lambda: True

    def tearDown(self):
        import torch

        torch.cuda.is_available = self._avail
        self.w4._DEV.clear()
        self.w4._DEV.update(self.saved)

    def _as(self, cc, smem):
        self.w4._DEV.update(
            checked=True, name=f"stub-{cc}", cc=cc, smem_optin=smem, small=(smem < self.w4.SMEM_LARGE_MIN), disabled={}
        )

    def test_h100_rows_unchanged(self):
        self._as("sm_90", 232448)
        self.assertEqual(self.w4._t10_cfg(), dict(BLOCK_SIZE_M=128, BLOCK_SIZE_H=32, num_warps=8, num_stages=3))
        self.assertIs(self.w4.default_tiles(), self.w4.H100_DEFAULT_TILES)
        self.assertEqual(
            self.w4.H100_DEFAULT_TILES["transition"],
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
            },
        )

    def test_a100_rows(self):
        self._as("sm_80", 166912)
        self.assertFalse(self.w4._DEV["small"])
        self.assertEqual(self.w4._t10_cfg(), dict(BLOCK_SIZE_M=64, BLOCK_SIZE_H=32, num_warps=4, num_stages=3))
        # Upstream's K tiles preserve the accumulation order.
        t = self.w4.default_tiles()
        self.assertEqual(t["transition"]["BLOCK_SIZE_K"], 64)
        self.assertEqual(t["s5_outgemm"]["TILE_K"], 64)
        self.assertEqual(
            (
                t["transition"]["BLOCK_SIZE_M"],
                t["transition"]["BLOCK_SIZE_N"],
                t["transition"]["num_stages"],
                t["transition"]["num_warps"],
            ),
            (128, 64, 3, 4),
        )

    def test_sm80_t10_row_is_smaller_than_the_refused_h100_row(self):
        """H100's T10 config exceeds sm_80 shared memory."""
        h, a = self.w4.T10_CFG, self.w4.T10_CFG_BY_CC["sm_80"]
        self.assertLessEqual(a["BLOCK_SIZE_M"], h["BLOCK_SIZE_M"])
        self.assertLessEqual(a["BLOCK_SIZE_H"] * a["num_stages"], h["BLOCK_SIZE_H"] * h["num_stages"])
        self.assertLess(
            a["BLOCK_SIZE_M"] * a["BLOCK_SIZE_H"] * a["num_stages"],
            h["BLOCK_SIZE_M"] * h["BLOCK_SIZE_H"] * h["num_stages"],
        )

    def test_small_smem_class_untouched(self):
        self._as("sm_89", 101376)
        self.assertTrue(self.w4._DEV["small"])
        self.assertIs(self.w4.default_tiles(), self.w4.SMALL_SMEM_TILES)
        self.assertEqual(self.w4._t10_cfg(), self.w4.T10_CFG)


if __name__ == "__main__":
    unittest.main()
