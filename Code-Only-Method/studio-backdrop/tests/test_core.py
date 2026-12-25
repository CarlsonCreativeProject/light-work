import socket
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from studio_backdrop import backdrop, color, grain, matting
from studio_backdrop import image_io as io
from studio_backdrop.cli import config, main


@pytest.fixture
def c():
    return config(["process", "unused"])


@pytest.mark.parametrize("ext", ["png", "tif"])
def test_depth(tmp_path, ext):
    x = np.arange(65536, dtype="uint16").reshape(256, 256)
    rgb = np.stack([x, x.T, 65535 - x], 2)
    photo = io.Photo(rgb, color.srgb(), {}, (300, 300), True)
    path = tmp_path / ("out." + ext)
    io.write(path, rgb, photo.icc, photo)
    assert np.array_equal(io.read(path).rgb, rgb)
    assert (
        np.max(abs(color.encode(color.decode(rgb.astype("f") / 65535)) * 65535 - rgb))
        < 0.1
    )


def test_color_and_alpha(c):
    assert abs(color.encode(np.array(0.5)) - 0.735357) < 1e-5
    x = np.ones((100, 200, 3), "f")
    a = np.full(x.shape[:2], 0.5, "f")
    c.decontaminate = False
    assert np.allclose(matting.composite(x, 0 * x, a, c), 0.5)
    a[:, :98] = 0
    a[:, 102:] = 1
    y = x * a[..., None] + 0.35 * (1 - a[..., None])
    c.decontaminate = True
    assert np.max(abs(matting.composite(y, x * 0, a, c) - a[..., None])) < 0.04


@pytest.mark.parametrize("method", ["ns", "telea"])
def test_inpaint(method):
    x = np.ones((160, 160, 3), "f") * 0.63
    hole = np.zeros(x.shape[:2], bool)
    hole[50:60, 60:70] = True
    x[hole] = 0
    out = backdrop.inpaint(x, hole, 4, method)
    assert abs(out - 0.63).max() < 0.0003


def test_surface(c):
    y, u = np.mgrid[:300, :400] / 400
    x = np.stack([0.4 + 0.12 * u, 0.3 + 0.1 * y * y, 0.3 + 0.08 * y * u], 2).astype("f")
    v = (u < 0.91) & (y > 0.04)
    fit = backdrop.fit(x, v, 2, {"warnings": []})
    assert np.max(abs(fit - x)) < 2e-6
    result = backdrop.extend(x, v, fit, c, 1)
    assert np.max(abs(result - x)) < 0.0002


def test_no_bleed(c):
    x = np.full((240, 240, 3), 0.5, "f")
    v = np.zeros((240, 240), bool)
    v[80:140, 70:130] = 1
    x[v] = [1, 0, 0]
    z, aux = backdrop.clean(x, ~np.zeros_like(v), v, c, None, v.shape, {"warnings": []})
    assert abs(z - 0.5).max() < 0.001
    assert np.allclose(aux["low"] + aux["high"], aux["extended"], atol=0.0001)


def test_noise(c):
    c.grain_intensity = 1
    cov = np.array([[1, 0.4, 0.1], [0.4, 1, 0.5], [0.1, 0.5, 1]]) * 1e-4
    z = np.full((512, 512, 3), 0.5, "f")
    q = z.copy()
    for x in (z, q):
        grain.add(x, (cov, 0.4, 0, 0), c, 42, {})
    assert np.array_equal(z, q)
    assert np.allclose(np.cov(z.reshape(-1, 3).T), cov, atol=4e-6)
    assert abs(z.mean() - 0.5) < 0.0002
    assert abs(np.corrcoef(z[1:].ravel(), z[:-1].ravel())[0, 1] - 0.4) < 0.12


def test_offline(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("Network access")

    monkeypatch.setattr(socket.socket, "connect", fail)
    x = np.full((280, 280, 3), 155, np.uint8)
    x[:30] = 5
    a = np.zeros(x.shape[:2], np.uint8)
    a[60:180, 130:160] = 255
    a[35:70, 145:148] = 255
    a[25:70, 155:158] = 255
    x[a > 0] = [50, 80, 175]
    f = tmp_path / "in.png"
    mask = tmp_path / "mask.png"
    out = tmp_path / "out.png"
    cv.imwrite(str(f), x)
    cv.imwrite(str(mask), a)
    assert (
        main(
            [
                "process",
                str(f),
                "--foreground-mask",
                str(mask),
                "--output",
                str(out),
                "--backdrop-box",
                "0",
                "35",
                "280",
                "280",
                "--debug",
            ]
        )
        == 0
    )
    y = cv.imread(str(out), -1)
    assert (y[a > 0] == x[a > 0].astype("uint16") * 257).all()
    assert y[:20].min() > 30000
    assert (tmp_path / "debug/out/metrics.json").exists()


def test_bad_polygon():
    with pytest.raises(ValueError):
        backdrop.polygon([[0, 0], [29, 29], [0, 29], [29, 0]], (30, 30))


@pytest.mark.model
def test_model(c):
    if not Path(c.model_path).is_file():
        pytest.skip("not provisioned")
    from studio_backdrop.segmentation import predict

    x = np.ones((224, 256, 3), "f")
    cv.circle(x, (130, 120), 70, (0.8, 0.2, 0.2), -1)
    a = predict(x, c, {})
    assert a[120, 130] > 0.95 and a[0, 0] < 0.05


def test_icc():
    path = Path("/usr/share/color/icc/compatibleWithAdobeRGB1998.icc")
    if path.exists():
        p = path.read_bytes()
    else:
        import imagecodecs

        p = imagecodecs.cms_profile("adobergb")
    z = np.random.default_rng(22).uniform(0.1, 0.9, (128, 128, 3)).astype("f")
    assert abs(color.convert(color.convert(z, p), p, True) - z).max() < 1 / 65535


@pytest.mark.parametrize("kind", ["box", "bilateral", "guided", "gaussian"])
def test_smooth_variants(c, kind):
    c.smooth_method = kind
    x = np.full((256, 256, 3), 0.5, "f")
    x[128:130] = 0.36
    v = np.ones(x.shape[:2], bool)
    z, _ = backdrop.clean(x, v, ~v, c, None, v.shape, {"warnings": []})
    assert z.std() < x.std() * 0.4


def test_closed_form(c, tmp_path):
    x = np.full((128, 128, 3), 0.5, "f")
    x[:, 60:] = 0.05
    t = np.zeros((128, 128), np.uint8)
    t[:, 50:70] = 128
    t[:, 70:] = 255
    c.trimap = str(tmp_path / "trimap.png")
    cv.imwrite(c.trimap, t)
    c.matting = "closed-form"
    metrics = {"warnings": []}
    a = matting.matte(x, c, None, metrics)
    assert not metrics["warnings"]
    assert a[:, 54].max() < 0.05 and a[:, 66].min() > 0.95


def test_batch(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    out = tmp_path / "out"
    mask = tmp_path / "mask.png"
    x = np.full((140, 156, 3), 180, np.uint8)
    a = np.zeros(x.shape[:2], np.uint8)
    a[35:110, 50:90] = 255
    x[a > 0] = 25
    cv.imwrite(str(mask), a)
    cv.imwrite(str(src / "a.png"), x)
    cv.imwrite(str(src / "b.png"), x)
    opt = [
        "batch",
        str(src),
        "--output-dir",
        str(out),
        "--foreground-mask",
        str(mask),
        "--workers",
        "2",
    ]
    assert main(opt) == 0
    assert len(list(out.glob("*.tiff"))) == 2
    assert main(opt) == 0
    assert "skipped" in (out / "report.json").read_text()
    assert (
        main(
            [
                "process",
                str(src / "a.png"),
                "--output",
                str(src / "a.png"),
                "--overwrite",
            ]
        )
        == 2
    )


def test_config(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text("smooth_strength: 0.1")
    assert (
        config(
            ["process", "img", "--config", str(f), "--smooth-strength", "0.9"]
        ).smooth_strength
        == 0.9
    )
    with pytest.raises(ValueError):
        config(["process", "img", "--shadow-strength", "2"])


def test_auto_edge(c):
    x = np.full((600, 400, 3), 0.67, "f")
    x[:42] = 0.15
    x[:, -20:] = 0.32
    p, conf = backdrop.auto(x, np.zeros(x.shape[:2], bool), c)
    assert not p[:40].any() and not p[:, -15:].any()
    assert p[80:, 50:340].all() and conf > 0.9


def test_lateral_flattening():
    y, x = np.mgrid[:400, :320].astype("f")
    base = 0.38 + 0.3 * y / 400 - 0.22 * x / 320
    plate = np.repeat(base[..., None], 3, axis=2)
    assert not backdrop.lateral_correction(plate, 0).any()
    new = plate + backdrop.lateral_correction(plate, 0.98)
    assert np.max(np.ptp(new, axis=1)) < 0.012
    assert new[-1].mean() - new[0].mean() > 0.26
    with pytest.raises(ValueError):
        config(["process", "test", "--even-strength", "1.1"])


def test_grain_uses_safe_paper_when_defect_rejection_fragments_samples():
    rng = np.random.default_rng(27)
    noise = rng.normal(0, .02, (480, 384, 1)).astype(np.float32)
    rgb = np.repeat(.4 + noise, 3, axis=2)
    paper = np.ones(rgb.shape[:2], dtype=bool)
    paper[:, :180] = False
    rgb[:, :180] = rng.random((480, 180, 3), dtype=np.float32)
    valid = paper.copy()
    valid[::4, ::4] = False

    metrics = {"warnings": []}
    estimate = grain.analyze(rgb, valid, None, metrics, fallback_valid=paper)

    assert estimate is not None
    assert not metrics["warnings"]
    np.testing.assert_allclose(metrics["grain_sigma"], .02, rtol=.15)
    np.testing.assert_allclose(estimate[0], .02**2, rtol=.3)


def test_grain_matches_coarse_texture_across_tones(c):
    rng = np.random.default_rng(72)
    height, width = 576, 960
    tones = np.linspace(.12, .8, 5, dtype=np.float32).repeat(width // 5)
    clean = np.broadcast_to(tones[None, :, None], (height, width, 3)).copy()
    noise = cv.GaussianBlur(rng.standard_normal((height, width), dtype=np.float32),
                             (0, 0), .65)
    rgb = clean + (noise / noise.std() * (.012 + .032 * tones))[..., None]
    metrics = {"warnings": []}
    empty = np.zeros(rgb.shape[:2], dtype=bool)
    estimate = grain.analyze(rgb, empty, None, metrics, fallback_valid=~empty)
    c.grain_intensity = 1
    output = clean.copy()
    grain.add(output, estimate, c, 33, metrics)

    for start in (24, 217, 409, 602, 794):
        sl = np.s_[:, start:start + 144, 0]
        desired = rgb[sl] - clean[sl]
        restored = output[sl] - clean[sl]
        assert restored.std() == pytest.approx(desired.std(), rel=.16)
        corr = lambda p: np.corrcoef(p[:, :-1].ravel(), p[:, 1:].ravel())[0, 1]
        assert corr(restored) == pytest.approx(corr(desired), abs=.08)


def test_coarse_grain_does_not_remove_paper_support_or_hide_a_speck(c):
    rng = np.random.default_rng(50)
    shape = (256, 288)
    y, x = np.indices(shape)
    rgb = np.repeat((.35 + .0004*y + .0002*x)[..., None], 3, axis=2).astype(np.float32)
    rgb += rng.normal(0, .012, (*shape, 1)).astype(np.float32)
    rgb[128, 132] -= .16
    paper = np.ones(shape, dtype=bool)
    excluded = np.zeros(shape, dtype=bool)
    shadow = np.zeros(shape, dtype=np.float32)

    _, layers = backdrop.clean(rgb, paper, excluded, c, None, shape, {"warnings": []},
                               shadow_override=shadow)

    assert layers["valid"].mean() > .90
    assert layers["defects"][128, 132]
