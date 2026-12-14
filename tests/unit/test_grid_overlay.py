"""Unit tests for screenshot grid overlay and grid_cell coordinate mapping."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from harmony_mobile_jev.perception.grid_overlay import draw_grid_overlay, grid_cell_to_xy


class TestGridOverlay(unittest.TestCase):
    def test_grid_cell_to_xy_center_and_sub_offsets(self) -> None:
        # 6x12 grid on 1200x2400 -> each cell is 200x200
        self.assertEqual(grid_cell_to_xy("A1", 1200, 2400, cols=6, rows=12), (100, 100))
        self.assertEqual(grid_cell_to_xy("F12", 1200, 2400, cols=6, rows=12), (1100, 2300))
        x_t, y_t = grid_cell_to_xy("B2.T", 1200, 2400, cols=6, rows=12)
        x_b, y_b = grid_cell_to_xy("B2.B", 1200, 2400, cols=6, rows=12)
        self.assertEqual(x_t, 300)
        self.assertLess(y_t, 300)
        self.assertGreater(y_b, 300)

        with self.assertRaises(ValueError):
            grid_cell_to_xy("Z99", 1200, 2400)

    def test_draw_grid_overlay_outputs_resized_jpg_and_keeps_orig_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "raw.png"
            out = Path(tmpdir) / "grid.jpg"
            Image.new("RGB", (1320, 2856), (240, 240, 240)).save(src)
            saved, ow, oh = draw_grid_overlay(src, out, cols=6, rows=12, max_width=900)
            self.assertTrue(saved.is_file())
            self.assertEqual((ow, oh), (1320, 2856))
            with Image.open(saved) as gimg:
                self.assertEqual(gimg.width, 900)


if __name__ == "__main__":
    unittest.main()
