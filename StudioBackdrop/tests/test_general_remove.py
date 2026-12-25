import numpy as np
import pytest

from StudioBackdrop.app import general_remove as remove
from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.masks import remove_coverage
from StudioBackdrop.app.quick_render import render_regions
from StudioBackdrop.app.sampling import InvalidSample
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke


def dab(x, y, radius, erase=False):
    return dict(points=[[x, y]], radius=radius, strength=100, softness=0, erase=erase)


def edit(*strokes, protect=False, engine=remove.CLASSIC):
    return dict(kind="remove_background", smart_remove=True, strokes=list(strokes),
                protect_subject=protect, remove_engine=engine)


@pytest.mark.parametrize(("verified", "expected"), [(False, remove.SUBJECT_FIRST_CLASSIC),
                                                    (True, remove.SUBJECT_FIRST)])
def test_commit_pins_reconstruction_for_local_model_availability(monkeypatch, verified, expected):
    monkeypatch.setattr(remove.models, "_verified", lambda *_: verified)
    pending = PendingStrokes()
    key = DraftKey(("fixture", "remove"), 1, "clean", "remove")
    pending.add(key, Stroke(((50, 50),), 9, 100, 0, 0))
    assert pending.take(key)["remove_engine"] == expected


def test_subject_interior_uses_local_model_before_the_flat_surface_repair(monkeypatch):
    image = np.full((156, 184, 3), 22000, np.uint16)
    matte = np.zeros(image.shape[:2], np.uint16)
    matte[42:114] = 65535
    image[matte == 0] = 46000
    image[72:80, 87:95] = 31000
    calls = []

    def predict(rgb, unavailable, *, accelerate=False):
        calls.append(unavailable.copy())
        return np.full(rgb.shape, 22000, np.float32)

    monkeypatch.setattr(remove, "_predict", predict)
    brush = dab(91, 76, 12)
    op = edit(brush, engine=remove.MATERIAL_EDGE)
    clean_regions(image, matte, {}, op)
    assert not calls

    op["remove_engine"] = remove.SUBJECT_FIRST
    result = clean_regions(image, matte, {}, op)
    painted = remove_coverage(matte.shape, [brush]) > 0
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], painted | (matte == 0))
    np.testing.assert_array_equal(result[~painted], image[~painted])
    np.testing.assert_array_equal(result[72:80, 87:95], 22000)


@pytest.mark.parametrize("retry", ["passes", "suspect", "unavailable"])
def test_suspect_backdrop_repair_retries_once_and_keeps_the_accepted_result(monkeypatch, retry):
    from StudioBackdrop.app import remove_quality

    image = np.full((156, 184, 3), 22000, np.uint16)
    image[72:80, 87:95] = 31000
    matte = np.zeros(image.shape[:2], np.uint16)
    brush = dab(91, 76, 12)
    painted = remove_coverage(matte.shape, [brush]) > 0
    previous = clean_regions(image, matte, {}, edit(brush, engine=remove.MATERIAL_EDGE_CLASSIC))
    attempts = []
    evaluated = []

    def predict(rgb, unavailable, *, accelerate=False):
        attempts.append(unavailable)
        if retry == "unavailable":
            raise InvalidSample("Local Remove model failed.")
        return np.full(rgb.shape, 23000, np.float32)

    def suspect(rgb, paint, donors, values):
        evaluated.append(values.copy())
        return len(evaluated) == 1 or retry == "suspect"

    monkeypatch.setattr(remove, "_predict", predict)
    monkeypatch.setattr(remove_quality, "suspect", suspect)
    result = clean_regions(image, matte, {}, edit(brush, engine=remove.SUBJECT_FIRST))
    assert len(attempts) == 1
    np.testing.assert_array_equal(attempts[0], painted)
    np.testing.assert_array_equal(result[~painted], image[~painted])
    if retry == "passes":
        np.testing.assert_array_equal(result[72:80, 87:95], 23000)
    else:
        np.testing.assert_array_equal(result, previous)


def test_unversioned_remove_retains_paper_replay(monkeypatch):
    from StudioBackdrop.app import remove_profiles

    monkeypatch.setattr(remove.models, "_verified", lambda *_: False)
    monkeypatch.setattr(remove_profiles, "repair", lambda *_: pytest.fail("Unversioned edit used the profile"))
    image = np.full((130, 190, 3), 23500, np.uint16)
    image[46:51, 48:54] = 0
    matte = np.zeros(image.shape[:2], np.uint16)
    op = edit(dab(50, 50, 9), engine=remove.PAPER_CLASSIC)
    expected = clean_regions(image, matte, {}, op)
    del op["remove_engine"]
    np.testing.assert_array_equal(clean_regions(image, matte, {}, op), expected)
    with pytest.raises(InvalidSample, match="unavailable repair engine"):
        clean_regions(image, matte, {}, dict(op, remove_engine=remove.PROFILE + "+future"))


def test_protection_and_legacy_defaults():
    photo = np.full((130, 190, 3), 23500, np.uint16)
    matte = np.full(photo.shape[:2], 65535, np.uint16)
    photo[46:51, 48:54] = 0
    brush = dab(50, 50, 9)
    assert np.all(clean_regions(photo, matte, {}, edit(brush)) == 23500)
    protected = edit(brush, protect=True)
    np.testing.assert_array_equal(clean_regions(photo, matte, {}, protected), photo)
    with pytest.raises(InvalidSample, match="subject mask"):
        clean_regions(photo, None, {}, protected)
    del protected["protect_subject"], protected["remove_engine"]
    np.testing.assert_array_equal(clean_regions(photo, matte, {}, protected), photo)


@pytest.mark.parametrize("engine", [remove.CLASSIC, remove.BACKGROUND_CLASSIC])
def test_large_subject_selection_is_not_limited_to_backdrop_defects(engine):
    image = np.full((680, 680, 3), 40000, np.uint16)
    matte = np.zeros(image.shape[:2], np.uint16)
    # Subtle differences normally preserved by broad studio lighting repair.
    matte[224:450, 222:426] = 1
    image[matte > 0] -= 470
    assert np.all(clean_regions(image, matte, {}, edit(dab(345, 345, 275), engine=engine)) == 40000)


def test_paint_and_erase_never_touch_protected_or_unpainted_pixels(monkeypatch):
    image = np.random.default_rng(83).integers(0, 55000, (203, 277, 3), dtype=np.uint16)
    matte = np.zeros(image.shape[:2], np.uint16)
    matte[:, :95] = 1
    valid = np.full(matte.shape, 65535, np.uint16)
    valid[80:85] = 0
    op = edit(dab(96, 103, 62), dab(125, 100, 12, True),
              protect=True, engine=remove.HYBRID)
    weight = remove_coverage(matte.shape, op["strokes"])
    changed = (weight > 0) & (matte == 0) & (valid != 0)

    def predict(rgb, unavailable):
        np.testing.assert_array_equal(unavailable, changed | (matte != 0) | (valid == 0))
        return np.full(rgb.shape, 65000, np.float32)

    monkeypatch.setattr(remove, "_predict", predict)
    result = clean_regions(image, matte, {"valid": valid}, op)
    np.testing.assert_array_equal(result[~changed], image[~changed])
    assert np.all(result[changed & (weight == 1)] == 65000)


def test_complete_repeat_preferred_over_network(monkeypatch):
    y, x = np.indices((183, 226))
    expected = np.repeat(np.where(x % 22 < 6, 8000, 32000)[..., None], 3, axis=2).astype(np.uint16)
    damaged = expected.copy()
    damaged[70:106, 82:118] = 0
    matte = np.zeros_like(x, dtype=np.uint16)
    monkeypatch.setattr(remove, "_predict", lambda *_: pytest.fail("exact repeat available"))
    result = clean_regions(damaged, matte, {}, edit(dab(100, 88, 33), engine=remove.HYBRID))
    np.testing.assert_array_equal(result, expected)


def test_replay_rejects_missing_or_modified_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_MODEL_DIR", str(tmp_path))
    assert remove.engine() == remove.SUBJECT_FIRST_CLASSIC
    (tmp_path / remove.LAMA["filename"]).write_bytes(b"damaged")
    assert remove.engine() == remove.SUBJECT_FIRST_CLASSIC
    image = np.random.default_rng(19).integers(0, 65536, (141, 163, 3), dtype=np.uint16)
    matte = np.zeros(image.shape[:2], np.uint16)
    with pytest.raises(InvalidSample, match="Restore the verified"):
        clean_regions(image, matte, {}, edit(dab(60, 80, 26), engine=remove.HYBRID))
    assert np.any(clean_regions(image, matte, {}, edit(dab(60, 80, 26))) != image)
    old_cpu = clean_regions(image, matte, {}, edit(dab(60, 80, 26), engine=remove.NEXT_CLASSIC))
    new_cpu = clean_regions(image, matte, {}, edit(dab(60, 80, 26), engine=remove.BACKGROUND_CLASSIC))
    np.testing.assert_array_equal(old_cpu, new_cpu)
    current_cpu = clean_regions(image, matte, {}, edit(dab(60, 80, 26), engine=remove.SURFACE_CLASSIC))
    np.testing.assert_array_equal(old_cpu, current_cpu)


def test_private_model_resolver(monkeypatch, tmp_path):
    app = tmp_path / "StudioBackdrop.app" / "Contents" / "Frameworks"
    pkg = app / "StudioBackdrop" / "packaging"
    pkg.mkdir(parents=True)
    (pkg / "private-developer-build").touch()
    (tmp_path / "private-model-directory.txt").write_text(str(tmp_path), encoding="utf8")
    monkeypatch.delenv("STUDIO_DEVELOPER_MODEL_DIR", raising=False)
    monkeypatch.setattr(remove.sys, "frozen", True, raising=False)
    monkeypatch.setattr(remove.sys, "_MEIPASS", str(app), raising=False)
    assert remove._weights() == tmp_path / remove.LAMA["filename"]


def test_native_patch_matches_whole_and_inference_uses_mapped_square(monkeypatch):
    image = np.random.default_rng(47).integers(0, 45000, (560, 710, 3), dtype=np.uint16)
    matte = np.ones(image.shape[:2], np.uint16)
    op = edit(dab(480, 128, 66), engine=remove.HYBRID)

    class Local:
        def run(self, outputs, inputs):
            assert outputs == ["output"]
            assert inputs["image"].shape == (1, 3, 512, 512)
            assert inputs["mask"].shape == (1, 1, 512, 512)
            assert not np.any(inputs["image"] * inputs["mask"])
            return [np.full_like(inputs["image"], 180.)]

    monkeypatch.setattr(remove.models, "_verified", lambda *_: True)
    monkeypatch.setattr(remove, "_session", lambda _: Local())
    result = clean_regions(image, matte, {}, op)
    updated = render_regions({"rgb": image, "matte": matte, "surfaces": {}}, op, 1)
    whole = image.copy()
    for (x, y, right, bottom), (pixels, _) in updated["patches"].items():
        whole[y:bottom, x:right] = pixels
    np.testing.assert_array_equal(whole, result)
    assert np.all(result[128, 480] == 180 * 257)


def test_detail_engine_recognizes_sparse_straight_edge(monkeypatch):
    image = np.full((240, 500, 3), 44000, np.uint16)
    image[:, 230:] = 3200
    matte = np.zeros(image.shape[:2], np.uint16)
    op = edit(dict(dab(60, 119, 47), points=[[60, 119], [430, 119]]), engine=remove.DETAIL)
    damaged = image.copy()
    damaged[116:121, 58:435] = 0
    calls = []

    def predict(rgb, unavailable, *, accelerate):
        calls.append(accelerate)
        return image.astype(np.float32)

    monkeypatch.setattr(remove, "_predict", predict)
    result = clean_regions(damaged, matte, {}, op)
    assert calls == [True]
    np.testing.assert_array_equal(result, image)


def test_detail_falls_back_on_nonfinite_gpu(monkeypatch):
    from StudioBackdrop.app import remove_metal
    monkeypatch.setattr(remove.models, "_verified", lambda *_: True)
    monkeypatch.setattr(remove, "_metal_available", lambda: True)
    monkeypatch.setattr(remove_metal, "predict", lambda *_: np.array([np.nan]))
    monkeypatch.setattr(remove, "_cpu", lambda _, pixels, holes: np.full_like(pixels, 95))
    image = np.zeros((30, 80, 3), np.uint16)
    out = remove._predict(image, np.zeros(image.shape[:2], bool), accelerate=True)
    np.testing.assert_allclose(out, 95 * 257, atol=.02)


def test_protect_subject_cannot_silently_apply_without_any_matte():
    image = np.zeros((100, 160, 3), np.uint16)
    base = dict(rgb=image, matte=image[:, :, 0], surfaces={})
    with pytest.raises(InvalidSample, match="No subject detected"):
        render_regions(base, edit(dab(50, 50, 12), protect=True, engine=remove.DETAIL), 1)


def test_reconstruct_uses_only_unpainted_donors_across_the_complete_gesture():
    y, x = np.indices((220, 315))
    clean = np.stack((36000 + 12*x + 7*y + (x-125)**2*.05,
                      32000 + 9*x + 5*y + (x-125)**2*.07,
                      29800 + 8*x + 3*y + (x-125)**2*.08), axis=2)
    clean = clean.round().astype(np.uint16)
    op = edit(dict(dab(55, 108, 24), points=[[55, 108], [207, 120], [259, 102]]),
              dab(177, 118, 7, erase=True), engine=remove.RECONSTRUCT_CLASSIC)
    weight = remove_coverage(x.shape, op["strokes"])
    painted = weight > 0
    first, second = clean.copy(), clean.copy()
    first[painted] = [40000, 32200, 28500]
    second[painted] = [21000, 13000, 58000]
    out = clean_regions(first, None, {}, op)
    rival = clean_regions(second, None, {}, op)
    np.testing.assert_array_equal(out[~painted], first[~painted])
    np.testing.assert_array_equal(out[weight == 1], rival[weight == 1])
    np.testing.assert_allclose(out[weight == 1], clean[weight == 1], atol=18)


def test_reconstruct_preserves_a_soft_shadow_without_retaining_painted_streaks():
    y, x = np.indices((300, 440))
    shadow = np.exp(-((y - 140 + .34*x) / 23)**2) * 7200
    tone = 37600 + 7*x - 4*y - shadow
    grain = np.random.default_rng(57).normal(0, 140, size=x.shape)
    clean = np.stack((tone + grain, tone - 2800 + grain, tone - 4900 + grain), axis=2)
    op = edit(dict(dab(110, 145, 28), points=[[110, 145], [320, 62]]),
              engine=remove.RECONSTRUCT_CLASSIC)
    weight = remove_coverage(x.shape, op["strokes"])
    paint = weight > 0
    photo = clean.clip(0, 65535).astype(np.uint16)
    photo[paint] = np.where((x[paint, None] % 9) < 2, 11000, 52000)
    result = clean_regions(photo, None, {}, op)
    np.testing.assert_array_equal(result[~paint], photo[~paint])
    delta = abs(result[weight == 1].astype(float) - clean[weight == 1])
    assert np.quantile(delta, .95) < 750
    assert np.std((result[..., 0] - tone)[weight == 1]) > 75


def test_reconstruct_rejoins_a_grazed_boundary_from_clean_banks():
    y, x = np.indices((235, 300))
    clean = np.where((y > 142 + .2*x)[..., None],
                     np.array([13200, 8700, 6100]), np.array([39500, 36000, 32600]))
    clean = clean.astype(np.uint16)
    matte = np.where(y > 142 + .2*x, 65535, 0).astype(np.uint16)
    op = edit(dab(145, 155, 26), engine=remove.RECONSTRUCT_CLASSIC)
    weight = remove_coverage(x.shape, op["strokes"])
    painted = weight > 0
    photo = clean.copy()
    photo[painted] = 28000
    result = clean_regions(photo, matte, {}, op)
    np.testing.assert_array_equal(result[~painted], photo[~painted])
    away = (abs(y - 142 - .2*x) > 3) & (weight == 1)
    assert np.quantile(abs(result[away].astype(float) - clean[away]), .95) < 1800


def test_reconstruct_protects_subject_and_respects_validity():
    image = np.full((160, 180, 3), 31500, np.uint16)
    y, x = np.indices(image.shape[:2])
    matte = (x > 82).astype(np.uint16)
    valid = (y > 53).astype(np.uint16)
    op = edit(dab(80, 66, 32), protect=True, engine=remove.RECONSTRUCT_CLASSIC)
    weight = remove_coverage(x.shape, op["strokes"])
    image[weight > 0] = 48000
    result = clean_regions(image, matte, {"valid": valid}, op)
    eligible = (weight > 0) & (matte == 0) & (valid != 0)
    np.testing.assert_array_equal(result[~eligible], image[~eligible])
    np.testing.assert_allclose(result[eligible & (weight == 1)], 31500, atol=1)


def test_local_structure_patch_replays_from_clean_samples_only():
    import cv2 as cv
    from StudioBackdrop.app.remove_reconstruct import _structure_clone

    y, x = np.indices((155, 166))
    color = np.where((x < 82 + (y - 76)**2 / 180)[..., None],
                     [18000, 10800, 7200], [44500, 40000, 33300])
    clean = (color + np.random.default_rng(88).integers(-150, 151, (*x.shape, 1))).astype(np.uint16)
    paint = ((x - 103)**2 + (y - 79)**2) < 34**2
    donors = ~paint
    first, second = clean.copy(), clean.copy()
    first[paint] = 0
    second[paint] = 62500
    try:
        cv.xphoto.INPAINT_SHIFTMAP
    except AttributeError:
        pytest.skip("OpenCV-contrib structure synthesis is unavailable")
    out = _structure_clone(first, paint, donors)
    rival = _structure_clone(second, paint, donors)
    assert out is not None
    np.testing.assert_array_equal(out, rival)
    assert np.quantile(abs(out - clean[paint]), .8) < 2000


def test_classical_contour_patch_returns_to_fallback_if_opencv_rejects_crop(monkeypatch):
    import cv2 as cv
    from StudioBackdrop.app.remove_reconstruct import _structure_clone

    image = np.full((100, 100, 3), 20000, np.uint16)
    paint = np.zeros(image.shape[:2], bool)
    paint[30:70, 30:70] = True

    def unavailable(*_):
        raise cv.error("unsupported crop")

    monkeypatch.setattr(cv.xphoto, "inpaint", unavailable)
    assert _structure_clone(image, paint, ~paint) is None
