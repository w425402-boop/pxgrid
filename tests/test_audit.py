"""Tests for :mod:`pxgrid.audit`."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from pxgrid.audit import (
    audit,
    chromatic_pixels,
    run_stats,
    unique_colors,
    verdict_for,
)


def blocks(arr: np.ndarray, step: int) -> np.ndarray:
    """Upscale an array by an integer factor with nearest-neighbour."""
    return np.repeat(np.repeat(arr, step, axis=0), step, axis=1)


def pixel_art(step: int = 8) -> Image.Image:
    """An 8-colour image upscaled by ``step``: what real pixel art looks like."""
    palette = np.array(
        [
            [[20, 30, 60], [220, 70, 60], [200, 180, 140], [40, 90, 70]],
            [[15, 20, 40], [180, 120, 90], [240, 240, 230], [60, 60, 80]],
        ],
        dtype=np.uint8,
    )
    return Image.fromarray(blocks(palette, step))


class RunStatsTests(unittest.TestCase):
    def test_two_pixel_blocks_read_as_pitch_two(self) -> None:
        row = np.array([[[0, 0, 0], [0, 0, 0], [9, 9, 9], [9, 9, 9]]], dtype=np.uint8)
        a = np.repeat(row, 4, axis=0)
        pitch, unit_ratio, pitch_share = run_stats(a, axis=1)
        self.assertEqual(pitch, 2)
        self.assertEqual(unit_ratio, 0.0)
        self.assertEqual(pitch_share, 1.0)

    def test_every_pixel_distinct_reads_as_unit_runs(self) -> None:
        ramp = np.arange(64, dtype=np.uint8).reshape(1, 64, 1)
        a = np.repeat(np.concatenate([ramp, ramp, ramp], axis=-1), 8, axis=0)
        pitch, unit_ratio, pitch_share = run_stats(a, axis=1)
        self.assertEqual(pitch, 1)
        self.assertEqual(unit_ratio, 1.0)
        self.assertEqual(pitch_share, 0.0)

    def test_single_pixel_image_does_not_crash(self) -> None:
        a = np.zeros((1, 1, 3), dtype=np.uint8)
        self.assertEqual(run_stats(a, axis=1), (1, 1.0, 0.0))


class AuditTests(unittest.TestCase):
    def test_palette_blocks_are_a_true_grid(self) -> None:
        a = audit(pixel_art(step=8))
        self.assertEqual(a.verdict, "true-grid")
        self.assertEqual((a.pitch_x, a.pitch_y), (8, 8))
        self.assertEqual(a.colors, 8)
        self.assertLess(a.unit_ratio, 0.5)
        self.assertGreaterEqual(a.pitch_share, 0.5)
        self.assertTrue(a.is_true_grid and a.on_grid)

    def test_upscale_factor_is_recovered(self) -> None:
        for step in (2, 3, 5, 8, 12):
            with self.subTest(step=step):
                a = audit(pixel_art(step=step))
                self.assertEqual(min(a.pitch_x, a.pitch_y), step)

    def test_smooth_gradient_is_an_illustration(self) -> None:
        w, h = 320, 180
        r = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
        g = np.tile(np.linspace(0, 255, h, dtype=np.uint8).reshape(-1, 1), (1, w))
        b = ((r.astype(np.int16) + g.astype(np.int16)) // 2).astype(np.uint8)
        a = audit(Image.fromarray(np.stack([r, g, b], axis=-1)))
        self.assertEqual(a.verdict, "pixel-styled-illustration")
        self.assertGreater(a.colors, 4096)
        self.assertFalse(a.on_grid)
        self.assertIn("never quantize", a.recommendation)

    def test_unique_colors_counts_triples(self) -> None:
        a = np.zeros((10, 10, 3), dtype=np.uint8)
        a[:5, :5] = [255, 0, 0]
        self.assertEqual(unique_colors(a), 2)

    def test_chromatic_pixels_finds_a_saturated_accent(self) -> None:
        a = np.full((20, 20, 3), 200, dtype=np.uint8)
        a[8:12, 8:12] = [222, 66, 57]  # #DE4239
        self.assertEqual(chromatic_pixels(a), 16)

    def test_chromatic_pixels_ignores_grey(self) -> None:
        a = np.full((20, 20, 3), 128, dtype=np.uint8)
        self.assertEqual(chromatic_pixels(a), 0)


class VerdictTests(unittest.TestCase):
    def test_noisy_but_consistent_grid_still_wins(self) -> None:
        self.assertEqual(verdict_for(5000, 8, 1.0), "true-grid")

    def test_big_palette_without_a_grid_is_an_illustration(self) -> None:
        self.assertEqual(verdict_for(50000, 2, 0.15), "pixel-styled-illustration")

    def test_small_palette_on_a_grid_wins(self) -> None:
        self.assertEqual(verdict_for(16, 4, 0.9), "true-grid")

    def test_small_palette_without_a_grid_is_native(self) -> None:
        self.assertEqual(verdict_for(16, 1, 0.0), "native-grid")
        self.assertEqual(verdict_for(16, 4, 0.2), "native-grid")


if __name__ == "__main__":
    unittest.main()
