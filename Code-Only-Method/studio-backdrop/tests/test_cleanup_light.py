import numpy as np

from studio_backdrop import cleanup_edges, cleanup_light
from studio_backdrop.cleanup_final import _continue_light


def _paper():
    y, x = np.indices((400, 300), dtype="f")
    even = 0.67 + y * 0.00046
    shade = even - 0.14 * ((x - 150) / 150) ** 2
    photo = np.repeat((shade**2)[..., None], 3, axis=2)
    alpha = np.zeros_like(x)
    outside = (x > 270) | (x < 30)
    aux = {"shadow": np.zeros_like(x), "floor": (y > 320).astype("f")}
    return photo, alpha, outside, aux


def test_balance_preserves_direction_while_opening_dark_sides():
    photo, a, out, aux = _paper()
    field = cleanup_light.balance(photo, a, out, aux, {})
    result = photo + cleanup_light.apply(field, photo)
    assert result[150, 32, 0] > photo[150, 32, 0] + 0.015
    assert result[275, 153, 0] > result[55, 153, 0] + 0.04
    assert abs(result[150, 32, 0] - result[150, 153, 0]) < abs(
        photo[150, 32, 0] - photo[150, 153, 0]
    )


def test_balance_leaves_gels_and_unsupported_surfaces():
    photo, a, out, aux = _paper()
    assert cleanup_light.balance(photo, a, out & False, aux, {}) is None
    assert (
        cleanup_light.balance(
            photo * np.array([0.23, 0.76, 1.0], dtype="f"), a, out, aux, {}
        )
        is None
    )
    assert cleanup_light.balance(photo, a + 1, out, aux, {}) is None
    photo[:, 150:] *= 0.4
    assert cleanup_light.balance(photo, a, out, aux, {}) is None


def test_diffusion_preserves_shadow_and_fine_detail():
    photo, a, out, aux = _paper()
    photo[80:86, 120:130] -= 0.012
    photo[140:170] *= 0.4
    aux["shadow"][140:170] = 1
    a[80:90, 210:235] = 1
    photo[:, ::2] += 0.006
    correction = cleanup_light.diffuse(photo, a, aux, True)
    np.testing.assert_array_equal(correction[140:170], 0)
    np.testing.assert_array_equal(correction[a > 0], 0)
    assert correction[83, 124, 0] > 0.004
    assert abs(correction[83, 124, 0] - correction[83, 125, 0]) < 0.001


def test_diffusion_fades_near_soft_wall_shadow():
    y, x = np.indices((500, 500), dtype="f")
    distance = np.hypot(x - 350, (y - 200) / 1.45)
    shadow = 0.65 * np.exp(-0.5 * (distance / 12) ** 4)
    tone = 0.71 + 0.00045 * (x - 350)
    tone -= 0.023 * np.exp(-0.5 * (distance / 28) ** 2)
    tone -= 0.020 * np.exp(-0.5 * (((x - 160) / 6) ** 2 + ((y - 180) / 6) ** 2))
    photo = np.repeat((tone**2)[..., None], 3, axis=2)

    correction = cleanup_light.diffuse(photo, np.zeros_like(x), {"shadow": shadow}, True)

    np.testing.assert_array_equal(correction[shadow > 0.018], 0)
    fringe = (distance < 36) & (shadow <= 0.018)
    assert np.max(np.abs(correction[fringe])) < 0.002
    assert correction[180, 160, 0] > 0.010


def test_margin_ends_before_clean_foreground():
    photo, a, _, aux = _paper()
    photo[:239, :40] = 0.01
    side, details = cleanup_edges._extend_side(np.sqrt(photo), a == 0, False, 0)
    assert details and side[210, 34] and not side[300:].any()


def test_continued_shadow_retains_contrast_and_direction():
    y, x = np.indices((480, 600), dtype="f")
    across = y - 0.165 * x
    tone = np.where((across > 264) & (across < 390), 0.18, 0.36).astype("f")
    outside = (x < 71) | (x > 530)
    tone[outside] = 0.05
    image = np.repeat(tone[..., None], 3, axis=2)
    field = _continue_light(image, ~outside, outside)
    above = field[outside & (across > 253) & (across < 260)]
    below = field[outside & (across > 268) & (across < 275)]
    assert above.mean() - below.mean() > 0.144
