import numpy as np

from StudioBackdrop.app.remove_quality import suspect


def test_streaks_in_a_smooth_repair_prompt_a_retry():
    y, x = np.mgrid[:100, :100]
    clean = 16000 + 50 * x + 25 * y + np.random.default_rng(14).normal(0, 70, x.shape)
    rgb = np.repeat(clean[..., None], 3, axis=2)
    paint = (abs(x - 50) < 15) & (abs(y - 50) < 12)
    streaks = 1400 * np.sin(x[paint] * np.pi / 4) * np.clip((11 - abs(y[paint] - 50)) / 4, 0, 1)

    assert not suspect(rgb, paint, ~paint, rgb[paint])
    assert suspect(rgb, paint, ~paint, rgb[paint] + streaks[:, None])


def test_contrast_step_at_the_paint_boundary_prompts_a_retry():
    y, x = np.mgrid[:100, :100]
    clean = 16000 + 50 * x + 25 * y
    rgb = np.repeat(clean[..., None], 3, axis=2)
    paint = (x - 50) ** 2 + (y - 50) ** 2 < 15 ** 2

    assert suspect(rgb, paint, ~paint, rgb[paint] + 2600)


def test_unbroken_clothing_seam_survives_the_quality_check():
    y, x = np.mgrid[:100, :100]
    clean = 16000 + 40 * x + 30 * y + 11000 * (x > .3 * y + 36)
    rgb = np.repeat(clean[..., None], 3, axis=2)
    paint = (x - 50) ** 2 + (y - 50) ** 2 < 15 ** 2
    damaged = rgb.copy()
    damaged[paint] = 22000

    assert not suspect(damaged, paint, ~paint, rgb[paint])


def test_flattened_grain_in_a_repair_prompts_a_retry():
    y, x = np.mgrid[:100, :100]
    tone = 16000 + 50 * x + 25 * y
    grain = np.random.default_rng(7).normal(0, 240, x.shape)
    rgb = np.repeat((tone + grain)[..., None], 3, axis=2)
    paint = (x - 50) ** 2 + (y - 50) ** 2 < 18 ** 2

    assert suspect(rgb, paint, ~paint, np.repeat(tone[paint, None], 3, axis=1))


def test_repeated_texture_detected_at_similar_contrast_to_the_original():
    y, x = np.mgrid[:100, :100]
    random = np.random.default_rng(7)
    tone = 16000 + 50 * x + 25 * y
    grain = random.normal(0, 240, x.shape)
    motif = random.normal(0, 240, (x.shape[0], 6))
    repeated = motif[y, x % 6]
    paint = (x - 50) ** 2 + (y - 50) ** 2 < 25 ** 2
    rgb = np.repeat((tone + grain)[..., None], 3, axis=2)
    values = np.repeat((tone + repeated)[paint, None], 3, axis=1)

    assert suspect(rgb, paint, ~paint, values)


def test_repeated_weave_visibly_continues_in_the_exposed_material():
    y, x = np.mgrid[:100, :100]
    random = np.random.default_rng(7)
    tone = 16000 + 50 * x + 25 * y
    motif = random.normal(0, 240, (x.shape[0], 6))
    repeated = motif[y, x % 6]
    paint = (x - 50) ** 2 + (y - 50) ** 2 < 25 ** 2
    rgb = np.repeat((tone + repeated)[..., None], 3, axis=2)
    damaged = rgb.copy()
    damaged[paint] = 18000

    assert not suspect(damaged, paint, ~paint, rgb[paint])


def test_samples_a_wide_repair_near_the_clean_boundary():
    y, x = np.mgrid[:450, :950]
    clean = 14000 + 15 * x + 12 * y
    rgb = np.repeat(clean[..., None], 3, axis=2)
    paint = (x > 80) & (x < 870) & (y > 35) & (y < 415)

    assert not suspect(rgb, paint, ~paint, rgb[paint])
    assert suspect(rgb, paint, ~paint, rgb[paint] + 2600)


def test_single_sample_is_insufficient_to_replace_a_wide_repair():
    y, x = np.mgrid[:450, :950]
    clean = 14000 + 15 * x + 12 * y
    rgb = np.repeat(clean[..., None], 3, axis=2)
    paint = (x > 80) & (x < 870) & (y > 35) & (y < 415)
    values = rgb[paint].copy()
    values[(abs(x[paint] - 199) < 72) & (y[paint] < 110)] += 2600

    assert not suspect(rgb, paint, ~paint, values)
