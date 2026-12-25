"""Background looks through the production worker and native controls."""

import shutil

import cv2 as cv
import imagecodecs
import numpy as np
import pytest
import tifffile
from studio_backdrop import color, image_io

from StudioBackdrop.app.treatment import match
from StudioBackdrop.app.worker import render
from StudioBackdrop.tests.test_worker import make_job


def make_scene(tmp_path, *, size, center, floor=False, wall=.55):
    y, x = np.indices(size)
    light = np.full(size, wall, dtype="f")
    if floor:
        light += .19 * np.clip((y - 100) / 14, 0, 1)
    rgb = np.repeat(light[..., None], 3, axis=2)
    subject = (abs(x - center) < 14) & (abs(y - 72) < 22)
    rgb[subject] = [.25, .12, .31]
    pixels = np.rint(color.encode(rgb) * 65535).astype("uint16")
    job = make_job(tmp_path, pixels, profile=imagecodecs.cms_profile("srgb"))
    for field, mask in (("foreground_mask", subject), ("shadow_mask", np.zeros_like(subject))):
        path = tmp_path / f"{center}-{field}.png"
        assert cv.imwrite(str(path), mask.astype("uint8") * 255)
        job[field] = str(path)
    job["backdrop_box"] = [0, 0, size[1] - 1, size[0] - 1]
    if floor:
        job["floor_start"] = .65
    return job, pixels, subject


def test_reference(tmp_path):
    source, _, _ = make_scene(tmp_path, size=(155, 180), center=57, floor=True, wall=.69)
    target, source_pixels, pose = make_scene(tmp_path, size=(136, 209), center=138)
    original = render(source, tmp_path / "reference")
    matched_job = match(original, target)
    frozen_digest = original["appearance"]["digest"]
    edited = render({**source, "revision": 2, "background_settings": {
        "mode": "replacement", "kind": "solid", "color": "#2541d9",
    }}, tmp_path / "edited")
    assert edited["appearance"]["digest"] != frozen_digest
    shutil.rmtree(tmp_path / "reference")
    destination = render(matched_job, tmp_path / "match")
    master = tifffile.imread(destination["master"])
    target_pose_unchanged = np.array_equal(master[pose], source_pixels[pose])
    reference_digest = destination["reference_digest"]
    skipped_regions = destination["skipped_regions"]
    default_shape, source_shape = master.shape, source_pixels.shape
    assert reference_digest == frozen_digest and target_pose_unchanged
    assert "floor" in skipped_regions and default_shape == source_shape
    assert any("floor" in warning for warning in destination["warnings"])
    assert master[35, 35, 1] > int(source_pixels[35, 35, 1]) + 4000


def test_match_keeps_target_sweep_and_shadow_geometry(tmp_path):
    source, _, _ = make_scene(tmp_path, size=(155, 180), center=57, floor=True, wall=.67)
    target, source_pixels, pose = make_scene(tmp_path, size=(160, 207), center=129, floor=True)
    target["floor_start"] = .52
    shadow = np.zeros(pose.shape, "uint8")
    shadow[126:142, 86:111] = 255
    source_pixels[shadow > 0] -= 11000
    target_pixels = make_job(tmp_path, source_pixels, profile=imagecodecs.cms_profile("srgb"))
    target.update(input=target_pixels["input"], sha256=target_pixels["sha256"])
    assert cv.imwrite(target["shadow_mask"], shadow)
    original = render(source, tmp_path / "reference-with-floor")
    before = render(target, tmp_path / "target-baseline")
    result = render(match(original, target), tmp_path / "target-match")
    output = tifffile.imread(result["master"])
    assert result["skipped_regions"] == []
    assert np.array_equal(output[pose], source_pixels[pose])
    for region in ("floor", "shadow"):
        assert np.array_equal(tifffile.imread(before["native_masks"][region]),
                              tifffile.imread(result["native_masks"][region]))
    assert output[148, 40, 0] > int(tifffile.imread(before["master"])[148, 40, 0]) + 2000
    assert output[134, 99, 0] < int(output[134, 131, 0]) - 4000


@pytest.mark.parametrize("settings", [
    {"kind": "solid", "color": "#da301a"},
    {"kind": "sampled", "sample": [.08, .08]},
    {"kind": "linear", "stops": [[0, 0, "#da301a"], [1, 0, "#1325db"]]},
    {"kind": "radial", "stops": [[.5, .5, "#da301a"], [1, .5, "#1325db"]]},
    {"kind": "multipoint", "stops": [[0, 0, "#da301a"], [1, 0, "#1325db"], [.5, 1, "#1bd92a"]]},
    {"kind": "image"},
])
def test_replacement(tmp_path, settings):
    job, source, pose = make_scene(tmp_path, size=(140, 197), center=93)
    settings = {"mode": "replacement", **settings}
    if settings["kind"] == "image":
        path = tmp_path / "wide-gamut.tif"
        profile = imagecodecs.cms_profile("adobergb")
        imported = np.broadcast_to(np.array([38000, 26000, 34000], dtype="uint16"), (53, 61, 3))
        tifffile.imwrite(path, imported, photometric="rgb", iccprofile=profile)
        settings["image"] = str(path)
    result = render({**job, "background_settings": settings}, tmp_path / "replace")
    output = image_io.read(result["master"])
    assert output.rgb.shape == source.shape
    assert np.array_equal(output.rgb[pose], source[pose])
    kind = settings["kind"]
    if kind == "sampled":
        assert np.max(abs(output.rgb[25, 35].astype(int) - source[11, 16])) < 15
    elif kind == "image":
        expected = color.convert(color.convert(imported[:1, :1].astype("f") / 65535, profile),
                                 output.icc, True)[0, 0] * 65535
        assert np.max(abs(output.rgb[25, 35] - expected)) < 15
    elif kind == "solid":
        assert output.rgb[25, 35, 0] > 4 * int(output.rgb[25, 35, 1])
    elif kind == "radial":
        assert output.rgb[70, 103, 0] > output.rgb[10, 184, 0]
    else:
        assert output.rgb[4, 12, 0] > output.rgb[4, 184, 0]
        assert output.rgb[4, 12, 2] < output.rgb[4, 184, 2]


def test_natural_preserves_exterior_and_lighting(tmp_path):
    y, x = np.indices((150, 220))
    light = .32 + .41 * (x / 219) + .08 * (y / 149)
    rgb = np.repeat(light[..., None], 3, axis=2).astype("f")
    rgb[:, :34] = [.11, .17, .35]
    rgb[68:72, 107:111] = .18
    pixels = np.rint(color.encode(rgb) * 65535).astype("uint16")
    job = make_job(tmp_path, pixels, profile=imagecodecs.cms_profile("srgb"))
    mask = tmp_path / "empty.png"
    assert cv.imwrite(str(mask), np.zeros(rgb.shape[:2], "uint8"))
    job.update(foreground_mask=str(mask), shadow_mask=str(mask), backdrop_box=[34, 0, 219, 149])
    natural = render({**job, "background_settings": {"mode": "natural"}}, tmp_path / "natural")
    seamless = render(job, tmp_path / "seamless")
    original = pixels.astype(int)
    retouched = tifffile.imread(natural["master"]).astype(int)
    filled = tifffile.imread(seamless["master"]).astype(int)
    assert np.array_equal(retouched[:, :28], original[:, :28])
    assert np.median(abs(filled[:, :28] - original[:, :28])) > 5000
    assert abs(retouched[95, 70, 0] - original[95, 70, 0]) < 2000
    assert retouched[69, 109, 0] > original[69, 109, 0] + 5000


def render_appearance_fixture(job, attempt, stage_callback):
    from StudioBackdrop.app.reference import capture
    from StudioBackdrop.app.surfaces import settings_for
    from StudioBackdrop.tests.test_window import render_review_fixture

    result = render_review_fixture(job, attempt, stage_callback)
    result["appearance"] = capture(
        np.full((48, 64, 3), .6, "f"), np.ones(64, "f"), {"wall": (None, settings_for({}))},
    )
    return result


def test_native_reference_edit(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialogButtonBox
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_appearance_fixture)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["result"] is not None)
    frozen = view.state["photos"]["A"]["result"]["appearance"]["digest"]
    view.background_action.trigger()
    dialog = view.background_dialog
    dialog.mode.setCurrentIndex(dialog.mode.findData("reference"))
    dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).click()
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] == 2)
    settings = view.state["photos"]["B"]["job"]["background_settings"]
    assert settings["reference"]["digest"] == frozen
    assert view.state["photos"]["A"]["job"]["revision"] == 1


def test_chained_match_preserves_unmatched_floor_appearance(tmp_path):
    wall, _, _ = make_scene(tmp_path, size=(150, 184), center=56, wall=.67)
    floor, floor_pixels, _ = make_scene(tmp_path, size=(160, 204), center=85, floor=True)
    destination, pixels, _ = make_scene(tmp_path, size=(160, 204), center=132, floor=True)
    wall["surface_settings"] = {"shadow_density": 0, "secondary_shadow": 0}
    floor["surface_settings"] = {"shadow_density": 1, "secondary_shadow": 1}
    noise = np.random.default_rng(5).integers(-180, 181, floor_pixels.shape, dtype="int16")
    textured = (floor_pixels.astype("int32") + noise).astype("uint16")
    grain_source = make_job(tmp_path, textured, profile=imagecodecs.cms_profile("srgb"))
    floor.update(input=grain_source["input"], sha256=grain_source["sha256"])
    shadow = np.zeros(pixels.shape[:2], "uint8")
    shadow[125:144, 168:187] = 255
    pixels[shadow > 0] -= 14000
    rendition = make_job(tmp_path, pixels, profile=imagecodecs.cms_profile("srgb"))
    destination.update(input=rendition["input"], sha256=rendition["sha256"])
    assert cv.imwrite(destination["shadow_mask"], shadow)
    original = render(wall, tmp_path / "first-wall")
    baseline = render(floor, tmp_path / "floor-baseline")
    intermediate = render(match(original, floor), tmp_path / "intermediate")
    final = render(match(intermediate, destination), tmp_path / "final")
    output = tifffile.imread(final["master"])
    regions = intermediate["appearance"]["regions"]
    assert regions["wall"]["shadow"]["shadow_density"] == 0
    assert regions["wall"]["grain"] == original["appearance"]["regions"]["wall"]["grain"]
    assert regions["floor"]["grain"] == baseline["appearance"]["regions"]["floor"]["grain"]
    assert regions["floor"]["grain"] != regions["wall"]["grain"]
    assert int(output[134, 154, 0]) - int(output[134, 177, 0]) > 6000


def test_match_uses_native_authored_floor_coverage(tmp_path):
    wall, _, _ = make_scene(tmp_path, size=(155, 180), center=57, wall=.92)
    floor, _, _ = make_scene(tmp_path, size=(198, 3201), center=405, floor=True)
    floor["mask_edits"] = [{
        "kind": "lasso", "mask": "floor", "operation": "subtract",
        "points": [(1750, 144), (1751, 144), (1751, 177), (1750, 177)],
    }]
    original = render(wall, tmp_path / "bright-wall")
    baseline = render(floor, tmp_path / "authored-floor")
    matched = render(match(original, floor), tmp_path / "matched-fine-floor")
    before = tifffile.imread(baseline["master"]).astype(int)
    after = tifffile.imread(matched["master"]).astype(int)
    native = tifffile.imread(matched["native_masks"]["floor"])
    assert native[158, 1750] == 0
    assert native[158, 1749] == 65535
    assert after[158, 1750, 0] - before[158, 1750, 0] > 4800
    assert abs(after[158, 1749, 0] - before[158, 1749, 0]) < 15


def test_tonal_grain_calibration_survives_reference_preset(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from studio_backdrop import grain
    from StudioBackdrop.app import presets, reference
    from StudioBackdrop.app.treatment import BackgroundTreatment

    calibration = {"sigma": .65, "tones": [.2, .8], "amplitudes": [.7, 1.3]}
    measurement = (np.eye(3) * .001, .5, 0, .001, calibration)
    config = SimpleNamespace(grain_mode="auto", grain_intensity=.85, seed=22)
    record = BackgroundTreatment._grain_record(measurement, config)
    plate = np.full((80, 80, 3), .4, np.float32)
    bend = np.ones(80)
    shadow = dict.fromkeys(reference.SHADOW_KEYS, .5)
    frozen = reference.capture(plate, bend, {"wall": (record, shadow)})
    settings = {"background_settings": {"mode": "reference", "reference": frozen}}
    path = tmp_path / "grain-preset.json"
    presets.save(path, settings)
    treatment = BackgroundTreatment(presets.load(path)["background_settings"])
    inherited = {"wall": reference.region_appearance(treatment.reference, "wall")}
    treatment.coverage = 1
    measurements = []
    monkeypatch.setattr(grain, "add", lambda bg, estimate, *_: measurements.append(estimate))

    treatment._match(plate, bend, inherited, {"wall": 1}, config, {"warnings": []})

    assert measurements[0][4] == calibration
