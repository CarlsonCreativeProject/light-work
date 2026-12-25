"""Sweep and shadow behavior through both render entry points."""

import cv2 as cv
import imagecodecs
import numpy as np
import pytest
import tifffile

from StudioBackdrop.app.surfaces import treat
from StudioBackdrop.app.worker import render
from StudioBackdrop.tests.test_worker import make_job


def scene():
    y, x = np.mgrid[:200, :250]
    floor_light = .60 + .12 * np.clip((y - 105) / 24, 0, 1)
    density = .17 * np.exp(-((x - 110) / 22) ** 4)
    coverage = (abs(x - 110) < 29) & (y > 32) & (y < 180)
    shadow = density * coverage
    clean = np.repeat((floor_light - shadow)[..., None], 3, axis=2).astype("f")
    rgb = clean.copy()
    rgb[155:157, 104:117] -= .22
    subject = ((x - 81) / 16) ** 2 + ((y - 59) / 28) ** 2 < 1
    rgb[subject] = np.array([.13, .21, .35])
    return rgb, clean, subject, coverage


@pytest.mark.parametrize("corrected", [False, True])
def test_shadow(corrected):
    rgb, clean, subject, shadow = scene()
    masks = {"subject": subject}
    if corrected:
        masks["shadow"] = shadow
    settings = {"sweep_position": .65}
    before = treat(rgb, masks, settings)
    after = treat(rgb, masks, {**settings, "wall_shadow_removal": 1})
    scuff = np.s_[155:157, 104:117]
    scuff_error_before = np.abs(rgb[scuff] - clean[scuff]).mean()
    scuff_error_after = np.abs(after[scuff] - clean[scuff]).mean()
    floor_contrast_preserved = abs(after[155, 162, 0] - after[155, 110, 0] - .17) < .045
    wall_shadow_before = before[65, 160, 0] - before[65, 110, 0]
    wall_shadow_after = after[65, 160, 0] - after[65, 110, 0]
    invented_contact = after[158, 81, 0] < clean[158, 81, 0] - .025
    protected_max_difference = np.max(np.abs(after[subject] - rgb[subject]))
    assert scuff_error_after < .045 < scuff_error_before and floor_contrast_preserved
    assert wall_shadow_after < .4 * wall_shadow_before
    assert not invented_contact and protected_max_difference == 0


def test_worker_surface_controls_and_native_masks(tmp_path):
    rgb, _, subject, shadow = scene()
    # Encode the fixture as sRGB before writing the rendition.
    from studio_backdrop.color import encode
    pixels = np.rint(encode(rgb) * 65535).astype("uint16")
    job = make_job(tmp_path, pixels, profile=imagecodecs.cms_profile("srgb"))
    for key, values in (("foreground_mask", subject), ("shadow_mask", shadow)):
        path = tmp_path / f"{key}.png"
        assert cv.imwrite(str(path), values.astype("uint8") * 255)
        job[key] = str(path)
    job["backdrop_box"] = [0, 0, 249, 199]
    job["surface_settings"] = {"sweep_position": .65}
    original = render(job, tmp_path / "baseline")
    job["surface_settings"]["wall_shadow_removal"] = 1
    after = render(job, tmp_path / "after")
    master = tifffile.imread(after["master"])
    baseline = tifffile.imread(original["master"])
    assert np.array_equal(master[subject], pixels[subject])
    assert int(master[65, 110, 0]) - int(baseline[65, 110, 0]) > 2500
    assert abs(int(master[155, 110, 0]) - int(baseline[155, 110, 0])) < 500
    assert set(after["native_masks"]) == {"subject", "backdrop", "floor", "transition", "exterior", "shadow"}
    for path in after["native_masks"].values():
        with tifffile.TiffFile(path) as file:
            page, = file.pages
            assert page.shape == subject.shape and page.dtype == np.uint16
            assert page.photometric == 1 and page.compression == 1


def test_surface_controls_submit_a_photo_revision(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialogButtonBox, QDoubleSpinBox
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["result"] is not None)
    view.surface_action.trigger()
    dialog = view.surface_dialog
    dialog.findChild(QDoubleSpinBox, "wall_shadow_removal").setValue(65)
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] == 2)
    assert view.state["photos"]["B"]["job"]["surface_settings"] == {"wall_shadow_removal": .65}
    assert "surface_settings" not in view.state["photos"]["A"]["job"]


def test_cleanup_reset_reaches_hidden_tabs(qtbot):
    from PySide6.QtWidgets import QDialogButtonBox, QPushButton, QTabWidget

    from StudioBackdrop.app.numeric import NumericLabel
    from StudioBackdrop.app.views import SurfaceDialog

    saved = {"sweep_position": .4, "floor_scuffs": .2, "shadow_density": .6}
    dialog = SurfaceDialog(saved, None, title="Background Cleanup", photo_name="photo.jpg")
    qtbot.addWidget(dialog)
    dialog.show()
    tabs = dialog.findChild(QTabWidget)
    assert tabs.currentIndex() == 0
    assert dialog.settings() == saved
    sweep = dialog.controls["sweep_position"]
    caption = next(label for label in dialog.findChildren(NumericLabel) if label.buddy() is sweep)
    assert sweep.toolTip() == caption.toolTip() == ""
    reset = next(button for button in dialog.findChildren(QPushButton) if button.text() == "Reset All Tabs")
    reset.click()
    assert dialog.controls["sweep_position"].text() == "Auto"
    assert dialog.settings() == {}
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons.button(QDialogButtonBox.StandardButton.Ok).text() == "Apply Cleanup"
    with qtbot.waitSignal(dialog.rejected):
        buttons.button(QDialogButtonBox.StandardButton.Cancel).click()
    assert saved == {"sweep_position": .4, "floor_scuffs": .2, "shadow_density": .6}


def test_contact_is_retained_when_cast_density_is_zero():
    rgb = np.full((150, 180, 3), .65, dtype="f")
    subject = np.zeros(rgb.shape[:2], bool)
    subject[45:116, 60:83] = True
    rgb[subject] = .3
    rgb[116, 64:79] = .25
    shadow = np.zeros_like(subject)
    shadow[116:129, 64:120] = True
    rgb[122:128, 91:116] = .45
    settings = {"sweep_position": .63, "shadow_density": 0, "secondary_shadow": 0}
    result = treat(rgb, {"subject": subject, "shadow": shadow}, settings)
    assert result[116, 71].mean() < .33
    assert result[125, 108].mean() > .61
    rgb[116, 64:79] = .65
    clear = treat(rgb, {"subject": subject, "shadow": shadow}, settings)
    assert clear[116, 71].mean() > .61


def test_wall_only_shadow_is_preserved_by_default():
    y, x = np.mgrid[:160, :240]
    shadow = .15 * np.exp(-((x - 112) / 22) ** 4 - ((y - 45) / 25) ** 4)
    rgb = np.repeat((.64 - shadow)[..., None], 3, axis=2).astype("f")
    settings = {"sweep_position": .8}
    original = treat(rgb, {}, settings)
    removed = treat(rgb, {}, {**settings, "wall_shadow_removal": 1})
    assert original[45, 164, 0] - original[45, 112, 0] > .12
    assert removed[45, 164, 0] - removed[45, 112, 0] < .03


def test_painted_shadow_is_excluded_from_lighting_fit(tmp_path):
    from studio_backdrop.color import encode

    rgb = np.full((200, 250, 3), .72, dtype="f")
    rgb[138:174, 84:165] = .40
    pixels = np.rint(encode(rgb) * 65535).astype("uint16")
    job = make_job(tmp_path, pixels, profile=imagecodecs.cms_profile("srgb"))
    mask = tmp_path / "empty.png"
    assert cv.imwrite(str(mask), np.zeros(rgb.shape[:2], "uint8"))
    job.update(
        foreground_mask=str(mask), shadow_mask=str(mask), backdrop_box=[0, 0, 249, 199],
        surface_settings={"sweep_position": .65, "shadow_density": 0, "secondary_shadow": 0},
    )
    baseline = render(job, tmp_path / "before")
    job["mask_edits"] = [{
        "kind": "lasso", "mask": "shadow", "operation": "add",
        "points": [(81, 135), (167, 135), (167, 176), (81, 176)],
    }]
    corrected = render(job, tmp_path / "after")
    before = tifffile.imread(baseline["master"])
    after = tifffile.imread(corrected["master"])
    assert tifffile.imread(corrected["native_masks"]["shadow"])[155, 120] == 65535
    assert int(after[155, 120, 0]) > int(before[155, 120, 0]) + 6500
    assert abs(int(after[155, 220, 0]) - int(before[155, 220, 0])) < 2000


def test_painted_floor_to_wall_receives_wall_cleanup(tmp_path):
    from studio_backdrop.color import encode

    rgb, _, subject, shadow = scene()
    pixels = np.rint(encode(rgb) * 65535).astype("uint16")
    job = make_job(tmp_path, pixels, profile=imagecodecs.cms_profile("srgb"))
    for key, values in (("foreground_mask", subject), ("shadow_mask", shadow)):
        path = tmp_path / f"{key}.png"
        assert cv.imwrite(str(path), values.astype("uint8") * 255)
        job[key] = str(path)
    job["backdrop_box"] = [0, 0, 249, 199]
    job["surface_settings"] = {"sweep_position": .65, "wall_shadow_removal": 1}
    baseline = render(job, tmp_path / "before")
    job["mask_edits"] = [{
        "kind": "lasso", "mask": "floor", "operation": "subtract",
        "points": [(72, 133), (152, 133), (152, 173), (72, 173)],
    }]
    corrected = render(job, tmp_path / "after")
    before = tifffile.imread(baseline["master"])
    after = tifffile.imread(corrected["master"])
    assert tifffile.imread(corrected["native_masks"]["floor"])[151, 110] == 0
    assert int(after[151, 110, 0]) > int(before[151, 110, 0]) + 5000
    assert abs(int(after[178, 110, 0]) - int(before[178, 110, 0])) < 2000


@pytest.mark.parametrize("seeded", [False, True])
def test_shadow_detection_rejects_one_sided_backdrop_falloff(seeded):
    from StudioBackdrop.app.shadows import coverage

    y, x = np.mgrid[:240, :300]
    paper = (x > 21) & (x < 277)
    light = .65 - .27 * ((x - 147) / 150) ** 2
    floor = np.clip((y - 165) / 25, 0, 1).astype("f")
    cast = .14 * np.exp(-((y - 200) / 9) ** 2) * (x < 150)
    rgb = np.repeat(np.where(paper, light - cast, .91)[..., None], 3, axis=2).astype("f")
    detected = np.zeros(paper.shape, "f")
    if seeded:
        detected[198:203, 34:112] = 1

    result = coverage(rgb, paper, floor, detected)

    assert np.max(result[30:150, 32:58]) < .1
    assert np.max(result[30:150, 235:264]) < .1
    if seeded:
        assert np.all(result[199:202, 39:100] == 1)
        assert np.max(result[217:232, 33:72]) < .1


def test_shadow_detection_extends_sparse_seeds_into_bounded_floor_cast():
    from StudioBackdrop.app.shadows import coverage

    y, x = np.mgrid[:240, :300]
    paper = (x > 21) & (x < 277)
    light = .65 - .08 * ((x - 147) / 150) ** 2
    cast = .16 * np.exp(-((x - 110) / 12) ** 2 - ((y - 209) / 13) ** 4)
    floor = np.clip((y - 165) / 25, 0, 1).astype("f")
    rgb = np.repeat(np.where(paper, light - cast, .91)[..., None], 3, axis=2).astype("f")
    seeds = np.zeros(paper.shape, "f")
    unseeded = coverage(rgb, paper, floor, seeds)
    seeds[207:209, 109:111] = 1

    result = coverage(rgb, paper, floor, seeds)

    assert np.all(unseeded[212:217, 107:114] < .1)
    assert np.all(result[212:217, 107:114] > .9)
    assert np.max(result[205:221, 145:166]) < .1


def test_shadow_detection_keeps_real_wall_shadow_near_paper_edge():
    from StudioBackdrop.app.shadows import coverage

    y, x = np.mgrid[:240, :300]
    paper = (x > 21) & (x < 277)
    light = .65 - .08 * ((x - 147) / 150) ** 2
    shadow = .16 * np.exp(-((x - 245) / 9) ** 2 - ((y - 82) / 25) ** 4)
    rgb = np.repeat(np.where(paper, light - shadow, .91)[..., None], 3, axis=2).astype("f")

    result = coverage(rgb, paper, np.zeros(paper.shape, "f"), np.zeros(paper.shape, "f"))

    assert result[82, 245] > .9
    assert result[82, 269] < .1
