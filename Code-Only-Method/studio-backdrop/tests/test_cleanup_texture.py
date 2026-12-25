from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from studio_backdrop import cleanup_final, matting


@pytest.fixture(scope="module")
def photographed_paper():
    height, width = 1500, 1200
    y, x = np.indices((height, width), dtype=np.float32)
    rng = np.random.default_rng(181)

    def band(sigma_x, sigma_y):
        white = rng.standard_normal(x.shape, dtype=np.float32)
        colored = cv.GaussianBlur(white, (0, 0), sigma_x, sigmaY=sigma_y)
        return colored / colored.std()

    fine = band(0.47, 0.94)
    coarse = band(2.35, 1.55)
    texture = np.stack(
        [
            0.0036 * fine + 0.0031 * coarse + 0.0011 * band(0.5, 0.65),
            0.0027 * fine + 0.0029 * coarse + 0.0015 * band(0.42, 0.64),
            0.0021 * fine + 0.0025 * coarse + 0.0021 * band(0.48, 0.53),
        ],
        axis=-1,
    )
    light = 0.33 + 0.000075 * y + 0.000035 * x
    paper = (light[..., None] + np.array([0.014, 0.0, -0.012], dtype="f")) + texture
    shadow = (y >= 1090) & (y < 1230)
    subject = ((x - 285) / 90) ** 2 + ((y - 1130) / 285) ** 2 < 1
    outside = x < 144
    photo = paper.copy()
    photo[shadow] *= 0.52
    photo[subject] = (0.67, 0.08, 0.48)
    photo[outside] = (0.13, 0.64, 0.18)
    alpha = subject.astype("f")

    def proxy(values, method=cv.INTER_AREA):
        return cv.resize(values, (800, 1000), interpolation=method)

    # Give the renderer the verified paper edge so this check isolates the
    # native-resolution material and its blend from detection heuristics.
    scene = (proxy(photo), proxy(alpha), proxy(outside.astype("uint8")) > 0, False)
    aux = {
        "cleanup_scene": scene,
        "valid": proxy((~(outside | subject | shadow)).astype("uint8")) > 0,
        "shadow": proxy(shadow.astype("f")),
    }
    return photo, paper, alpha, aux, shadow


def _render(photograph, mode="auto", intensity=0.85, seed=24, metrics=None):
    photo, _, alpha, aux, _ = photograph
    config = SimpleNamespace(grain_mode=mode, grain_intensity=intensity, seed=seed)
    if metrics is None:
        metrics = {}
    metrics.update(warnings=[], cleanup_geometry={"noise": 0.001})
    return cleanup_final.render(
        photo, np.empty_like(photo), alpha, aux, config, metrics
    )


@pytest.fixture(scope="module")
def filled_paper(photographed_paper):
    return _render(photographed_paper)


def _bands(photo):
    smooth = cv.GaussianBlur(photo, (0, 0), 1.0)
    return photo - smooth, smooth - cv.GaussianBlur(photo, (0, 0), 4.0)


def _std(band):
    return band.std(axis=(0, 1))


def _correlations(samples):
    red, green = samples[..., 0], samples[..., 1]

    def correlation(first, second):
        return np.corrcoef(first.ravel(), second.ravel())[0, 1]

    return [
        correlation(red[:, 1:], red[:, :-1]),
        correlation(red[1:], red[:-1]),
        correlation(red, green),
    ]


@pytest.mark.parametrize(
    "columns",
    [
        pytest.param(slice(26, 119), id="fill"),
        pytest.param(slice(139, 157), id="paper-edge"),
        pytest.param(slice(167, 184), id="transition-center"),
        pytest.param(slice(192, 207), id="transition-tail"),
    ],
)
def test_fill_matches_native_texture_across_join(
    photographed_paper, filled_paper, columns
):
    _, paper, _, _, _ = photographed_paper
    reference = _bands(paper)
    restored = _bands(filled_paper)
    region = np.s_[90:770, columns]
    for name, observed, expected in zip(("fine", "middle"), restored, reference):
        np.testing.assert_allclose(
            _std(observed[region]) / _std(expected[region]),
            1,
            atol=0.20,
            err_msg=f"{name} texture RMS relative to photographed paper",
        )
        np.testing.assert_allclose(
            _correlations(observed[region]),
            _correlations(expected[region]),
            atol=0.13,
            err_msg=f"{name} horizontal, vertical, and cross-channel correlation",
        )


def test_texture_continues_paper_without_subject_or_shadow_edge_color(
    photographed_paper, filled_paper
):
    photo, _, alpha, _, shadow = photographed_paper
    composite = matting.composite(
        photo, filled_paper, alpha, SimpleNamespace(decontaminate=False, tile_size=512)
    )
    np.testing.assert_array_equal(composite[alpha == 1], photo[alpha == 1])
    core = shadow & (np.arange(alpha.shape[1]) > 380) & (alpha == 0)
    np.testing.assert_array_equal(filled_paper[core], photo[core])
    clear = filled_paper[940:1020, 35:95]
    shadow_fill = filled_paper[1135:1170, 35:95]
    assert clear[..., 0].mean() - shadow_fill[..., 0].mean() > 0.13
    assert np.max(abs((clear[..., 0] - clear[..., 1]) - 0.014)) < 0.025
    assert np.max(abs((shadow_fill[..., 0] - shadow_fill[..., 1]) - 0.007)) < 0.025


def test_cleanup_texture_seed_and_disabled_grain(photographed_paper, filled_paper):
    np.testing.assert_array_equal(_render(photographed_paper), filled_paper)
    interior = np.s_[90:770, 26:119]
    alternate = _render(photographed_paper, seed=2)
    assert np.mean(abs(alternate[interior] - filled_paper[interior])) > 0.001
    off = _render(photographed_paper, mode="off")
    np.testing.assert_array_equal(off, _render(photographed_paper, mode="off", seed=2))
    np.testing.assert_array_equal(off, _render(photographed_paper, intensity=0))
    _, paper, _, _, _ = photographed_paper
    assert (
        _std(_bands(off)[0][interior]) < 0.30 * _std(_bands(paper)[0][interior])
    ).all()


def test_cleanup_uses_statistical_grain_when_only_small_samples_are_clean(
    photographed_paper,
):
    photo, paper, alpha, aux, shadow = photographed_paper
    defects = np.ones(alpha.shape, dtype=np.uint8)
    # One clean sample fits the statistical estimator, but the usable area
    # is too small to provide a bank of independent native donors.
    defects[250:390, 378:518] = 0
    constrained = photo, paper, alpha, {**aux, "defects": defects}, shadow
    metrics = {}
    restored = _render(constrained, metrics=metrics)
    alternate = _render(constrained, seed=2)
    assert metrics["cleanup_texture"] == "statistical-fallback"
    assert not metrics["warnings"]
    interior = np.s_[120:500, 25:95]
    grain = restored[interior] - alternate[interior]
    assert 0.001 < grain.std() < 0.01
    assert abs(grain.mean()) < 0.0002


def test_cleanup_leaves_full_frame_paper_to_existing_cleanup(photographed_paper):
    _, paper, alpha, aux, shadow = photographed_paper
    proxy, proxy_alpha, outside, canvas = aux["cleanup_scene"]
    size = proxy.shape[1], proxy.shape[0]
    scene = (
        cv.resize(paper, size, interpolation=cv.INTER_AREA),
        np.zeros_like(proxy_alpha),
        np.zeros_like(outside),
        canvas,
    )
    whole_paper = (
        paper,
        paper,
        alpha * 0,
        {
            "cleanup_scene": scene,
            "valid": np.ones_like(outside),
            "shadow": np.zeros_like(aux["shadow"]),
        },
        shadow,
    )
    metrics = {}
    auto = _render(whole_paper, metrics=metrics)
    np.testing.assert_array_equal(auto, _render(whole_paper, mode="off"))
    assert metrics["cleanup_exterior"] == 0
    assert "cleanup_texture" not in metrics
