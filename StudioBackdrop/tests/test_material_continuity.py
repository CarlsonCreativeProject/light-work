import cv2 as cv
import numpy as np
from studio_backdrop.pale_continuity import restore_material


def test_enclosed_missing_material_requires_source_continuity():
    rgb = np.full((180, 240, 3), [0.88, 0.83, 0.84], dtype="f")
    rgb[:, :20] = [0.74, 0.76, 0.78]
    alpha = np.ones(rgb.shape[:2], dtype="f")
    alpha[:, :20] = 0
    hole = np.s_[40:51, 42:58]
    opening = np.s_[41:52, 91:107]
    translucent = np.s_[42:53, 139:155]
    guarded = np.s_[43:54, 186:202]
    alpha[hole] = alpha[opening] = alpha[guarded] = 0.05
    alpha[translucent] = 0.35
    # Both the opening and the translucent spot have a weak, coherent step
    # visible in the source, despite a small difference from the bright cloth.
    rgb[opening] -= 0.019
    rgb[translucent] -= 0.016
    # Low-amplitude fabric grain continues across the false hole.
    rgb += np.random.default_rng(22).normal(0, 0.003, rgb.shape[:2])[..., None]
    hair = np.zeros(alpha.shape, bool)
    hair[guarded] = True
    metrics = {}
    revised = restore_material(rgb, alpha, hair, metrics, 0.7)

    assert np.all(revised[hole] == 1)
    assert np.array_equal(revised[opening], alpha[opening])
    assert np.array_equal(revised[translucent], alpha[translucent])
    assert np.array_equal(revised[guarded], alpha[guarded])
    assert metrics["material_hole_pixels"] == alpha[hole].size
    assert metrics["material_arcs_pixels"] == 0


def test_bright_edge_recovers_material_without_filling_supporting_paper():
    alpha = np.zeros((200, 280), dtype="f")
    alpha[18:183, 36:218] = 1
    alpha[58:130, 213:218] = 0
    alpha[137:161, 213:218] = 0
    alpha[165:177, 213:218] = 0
    rgb = np.full((*alpha.shape, 3), [0.75, 0.77, 0.80], dtype="f")
    rgb[18:183, 36:218] = [0.88, 0.82, 0.84]
    # The small notch is an actual gap and the square below it is hair.
    rgb[137:161, 213:218] = rgb[0, 0]
    rgb = cv.GaussianBlur(rgb, (0, 0), 0.7)
    hair = np.zeros(alpha.shape, bool)
    hair[165:177, 211:220] = True

    metrics = {}
    revised = restore_material(rgb, alpha, hair, metrics, 0.7)

    assert np.mean(revised[65:123, 213:217]) > 0.95
    assert not revised[141:157, 214:219].any()
    assert not revised[:, 220:].any()
    assert np.array_equal(revised[hair], alpha[hair])
    assert not np.any(revised < alpha)
    assert metrics["material_arcs_pixels"] > 100
