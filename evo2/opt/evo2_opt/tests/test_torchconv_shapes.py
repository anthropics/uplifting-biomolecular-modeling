"""Tests for the shape helpers of the torch FFT convolution."""

import unittest

from evo2_opt.kit import kshapes as KS


class TestTorchConvShapes(unittest.TestCase):
    def test_filter_tiles_cover_every_channel_once_in_order(self):
        for D, tile in ((4096, 512), (8192, 512), (4096, 4096), (100, 512), (1000, 512), (513, 512), (1, 512)):
            tiles = KS.filter_tiles(D, tile)
            self.assertEqual(tiles[0][0], 0)
            self.assertEqual(tiles[-1][1], D)
            for (a, b), (c, _) in zip(tiles, tiles[1:]):
                self.assertEqual(b, c)
            for a, b in tiles:
                self.assertTrue(0 < b - a <= tile)
            self.assertEqual(sum(b - a for a, b in tiles), D)
            self.assertEqual(len(tiles), -(-D // tile))
        self.assertEqual(KS.filter_tiles(4096, 512), [(i * 512, (i + 1) * 512) for i in range(8)])
        with self.assertRaises(AssertionError):
            KS.filter_tiles(0, 512)

    def test_out_view_fits_in_the_full_row_spectrum_storage(self):
        for B, D, L in ((1, 4096, 8192), (4, 8192, 8192), (3, 4096, 3001), (1, 8192, 32768)):
            need, have = KS.out_view_floats(B, D, L)
            self.assertEqual(need, B * D * 2 * L)  # [B, D, 2L] fp32.
            self.assertEqual(have, 2 * need)
            self.assertLessEqual(need, have)

    def test_group_rows_of_the_medium_filter(self):
        self.assertEqual(KS.group_rows(4096, 256), 16)  # Evo 2 7B medium filters: 256 groups.
        self.assertEqual(KS.group_rows(8192, 512), 16)
        self.assertEqual(KS.group_rows(4096, 1), 4096)
        self.assertEqual(KS.group_rows(4096, None), 1)
        self.assertEqual(KS.group_rows(4096, 4096), 1)
        self.assertEqual(KS.group_rows(100, 7), 1)


if __name__ == "__main__":
    unittest.main()
