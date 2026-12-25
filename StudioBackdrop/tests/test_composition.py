import cv2 as cv
import imagecodecs
import numpy as np
import pytest
from studio_backdrop import image_io

from StudioBackdrop.app.composition import Frame, replay
from StudioBackdrop.app.review import approval_keys, reduce, save_snapshot
from StudioBackdrop.app.worker import render
from StudioBackdrop.tests.test_worker import make_job


def test_reframe(tmp_path):
    y, x = np.mgrid[:84, :112]

    def scene(center, target_x, sample_x):
        subject = (x - center)**2 + (y - 30)**2 < 11**2
        rgb = np.repeat((40000 + 150*x + 15*y).astype(np.uint16)[..., None], 3, axis=2)
        rgb[subject] = [60000, 5000, 15000]
        job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
        matte = tmp_path / f"pose-{center}.png"
        cv.imencode(".png", subject.astype(np.uint8) * 255)[1].tofile(matte)
        repair = {
            "kind": "clone", "source": [sample_x / 111, 27 / 83], "visible": True,
            "target": {"kind": "lasso", "points": [(target_x-2, 52), (target_x+2, 52),
                                                    (target_x+2, 56), (target_x-2, 56)]},
        }
        return {**job, "foreground_mask": str(matte), "floor_start": .75,
                "backdrop_box": [0, 0, 111, 83], "edit_stack": [repair]}, subject

    source, source_pose = scene(36, 50, 66)
    destination, destination_pose = scene(64, 85, 18)
    source["background_settings"] = {"mode": "natural"}
    settings = {**source, "frame_settings": {"units": "px", "left": -24}}
    adjusted = replay(destination, {"background_settings": settings["background_settings"],
                                    "edit_stack": source["edit_stack"],
                                    "foreground_mask": source["foreground_mask"]})
    initial = render(adjusted, tmp_path / "first")
    output = image_io.read(initial["master"]).rgb
    own_repairs_retained = (adjusted["edit_stack"] == destination["edit_stack"]
                            and np.array_equal(output[54, 85], output[27, 18]))
    matte = image_io.mask(initial["alpha"], destination_pose.shape)
    transferred_contours = np.array_equal(matte, source_pose)
    assert own_repairs_retained and not transferred_contours
    np.testing.assert_array_equal(matte, destination_pose)

    state = reduce({}, {"type": "initialize", "jobs": [adjusted]})
    state = reduce(state, {"type": "complete", "result": initial})
    state = reduce(state, {**adjusted, "type": "approve"})
    assert save_snapshot(state)
    state = reduce(state, {**adjusted, "type": "edit", "frame_settings": settings["frame_settings"]})
    row = state["photos"][adjusted["photo_id"]]
    bad_job = row["job"]
    rejected = render(bad_job, tmp_path / "second")
    state = reduce(state, {"type": "complete", "result": rejected})
    state = reduce(state, {**bad_job, "type": "approve"})
    row = state["photos"][adjusted["photo_id"]]
    last_valid_master_preserved = row["last_valid_result"]["master"] == initial["master"]
    needs_review = row["status"] == "Needs Review" and any(
        "outside" in warning for warning in row["result"]["warnings"]
    )
    exportable = bool(save_snapshot(state) or approval_keys(state))
    assert last_valid_master_preserved and needs_review and not exportable

    state = reduce(state, {**bad_job, "type": "edit", "frame_settings": {"left": 8, "right": -5}})
    recovery = render(state["photos"][adjusted["photo_id"]]["job"], tmp_path / "third")
    frame = Frame.from_record(recovery["frame"])
    assert frame.source_point(0, 0) == (-8, 0)
    framed = image_io.read(recovery["master"]).rgb
    np.testing.assert_array_equal(framed[:, 8:], output[:, :-5])
    assert framed.shape == (84, 115, 3)
    alpha = image_io.mask(recovery["alpha"], framed.shape[:2])
    np.testing.assert_array_equal(alpha[:, 8:], destination_pose[:, :-5])


def test_environment_extension():
    rgb = np.full((60, 70, 3), 13000, np.uint16)
    rgb[42:47, 65:] = 4500
    rgb[14:18, 66:] = [61000, 5000, 5000]
    matte = np.zeros(rgb.shape[:2], np.uint16)
    matte[14:18, 66:] = 65535
    frame = Frame.from_settings({"right": 10}, rgb.shape)
    output = frame.render(rgb, matte)
    np.testing.assert_array_equal(output[:, :70], rgb)
    assert np.all(output[42:47, 70:] == 4500)
    assert np.all(output[14:18, 70:] == 13000)
    assert frame.clips_anatomy(matte)
    assert not np.any(frame.matte(matte)[:, 70:])


@pytest.mark.parametrize("edge, rotation", (("right", 0), ("top", 1), ("left", 2), ("bottom", 3)))
def test_extension_continues_lighting_and_grain(edge, rotation):
    rng = np.random.default_rng(2026)
    y, x = np.mgrid[:90, :130]
    grain = rng.normal(0, 85, size=x.shape)
    rgb = np.repeat((25000 + 17*y - 31*x + grain)[..., None], 3, axis=2).astype(np.uint16)
    source = np.rot90(rgb, rotation)
    matte = np.zeros(source.shape[:2], np.uint16)
    frame = Frame.from_settings({edge: 36}, source.shape)
    output = frame.render(source, matte)
    destination = np.zeros_like(output)
    assert frame.render(source, matte, output=destination) is destination
    np.testing.assert_array_equal(destination, output)
    result = np.rot90(output, -rotation)
    np.testing.assert_array_equal(result[:, :130], rgb)
    tone = result[..., 0].mean(axis=0)
    assert abs(tone[130] - tone[129] + 31) < 30
    assert tone[130] - tone[-1] > 850
    source_grain = np.diff(rgb[:, -36:, 0].astype(np.float32), axis=1).std()
    extension_grain = np.diff(result[:, 130:, 0].astype(np.float32), axis=1).std()
    assert .75 * source_grain < extension_grain < 1.25 * source_grain


def test_settings_only_preset(tmp_path):
    from StudioBackdrop.app import presets, reference

    photo = {
        "input": "/private/photo.tif", "edit_stack": [{"kind": "clone", "source": [.2, .6]}],
        "frame_settings": {"units": "%", "left": 10, "right": 10, "aspect": 1.},
        "background_settings": {"mode": "replacement", "kind": "sampled", "sample": [.1, .3]},
        "surface_settings": {"floor_scuffs": .8},
    }
    path = tmp_path / "studio.json"
    presets.save(path, photo)
    settings = presets.load(path)
    assert settings == {key: photo[key] for key in ("frame_settings", "surface_settings")}
    small = Frame.from_settings(settings["frame_settings"], (80, 100))
    large = Frame.from_settings(settings["frame_settings"], (160, 200))
    assert (small.width, small.height, small.x, small.y) == (120, 120, -10, -20)
    assert (large.width, large.height, large.x, large.y) == (240, 240, -20, -40)

    plate = np.full((12, 12, 3), .5, dtype=np.float32)
    look = reference.capture(plate, np.ones(12), {
        "wall": (None, dict.fromkeys(reference.SHADOW_KEYS, 1.)),
    })
    settings = {"background_settings": {"mode": "reference", "reference": look}}
    presets.save(path, settings)
    assert presets.load(path) == settings


def render_frame_fixture(job, attempt, stage_callback):
    import tifffile

    from StudioBackdrop.tests.test_repairs import unmasked_review

    result = unmasked_review(job, attempt, stage_callback)
    if not job.get("frame_settings"):
        return result
    original = image_io.read(result["master"])
    frame = Frame.from_settings(job["frame_settings"], original.rgb.shape)
    coverage = np.zeros(original.rgb.shape[:2], np.uint16)
    framed = attempt / "framed.tif"
    tifffile.imwrite(framed, frame.render(original.rgb, coverage),
                     photometric="rgb", iccprofile=original.icc)
    alpha = attempt / "framed-alpha.png"
    cv.imencode(".png", frame.matte(coverage))[1].tofile(alpha)
    return {**result, "master": str(framed), "alpha": str(alpha), "frame": frame.record,
            "source_master": result["master"], "source_alpha": result["alpha"]}


def test_native_framing_and_original_coordinates(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtWidgets import QDialogButtonBox

    from StudioBackdrop.app.numeric import NumericLabel
    from StudioBackdrop.app.views import FrameDialog
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_frame_fixture)
    view.views["Retouch"].trigger()
    view.frame_action.trigger()
    dialog = view.findChild(FrameDialog)
    assert dialog is not None
    left_margin = dialog.margins["left"]
    caption = next(label for label in dialog.findChildren(NumericLabel) if label.buddy() is left_margin)
    assert left_margin.toolTip() == caption.toolTip() == ""
    qtbot.waitUntil(lambda: dialog.preview.photo is not None and not dialog.preview._rect.isEmpty())
    assert dialog.status.text() == "64 × 48 pixels"
    point = dialog.preview._handles()["left"].toPoint()
    qtbot.mousePress(dialog.preview, Qt.MouseButton.LeftButton, pos=point)
    qtbot.mouseMove(dialog.preview, point - QPoint(40, 0))
    qtbot.mouseRelease(dialog.preview, Qt.MouseButton.LeftButton, pos=point - QPoint(40, 0))
    assert dialog.margins["left"].value() > 0
    dialog.margins["left"].setValue(8)
    dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).click()
    qtbot.waitUntil(lambda: view.canvas.frame is not None)
    assert view.canvas.frame.x == -8
    assert view.canvas.oriented_size.width() == 64
    for original in (QPointF(23, 12), QPointF(29, 32), QPointF(34, 32), QPointF(34, 36)):
        displayed = view.canvas.framed_point(original)
        screen = view.canvas.source_transform.map(displayed)
        assert (view.canvas._input_point(screen) - original).manhattanLength() < .01

    added_margin = view.canvas.source_transform.map(QPointF(4, 12))
    assert view.canvas._input_point(added_margin) is None
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.canvas.frame.x == -8 and view.canvas.is_fit


def test_large_frame_preview_before_apply(qtbot):
    from PySide6.QtCore import QObject, QPoint, Signal
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QDialogButtonBox

    from StudioBackdrop.app.views import FrameDialog

    class Cache(QObject):
        updated = Signal()
        ready = False

        def get(self, path, **kwargs):
            if self.ready:
                image = QImage(384, 384, QImage.Format.Format_RGB888)
                image.fill(QColor("#38a85a" if path == "master" else "#000000"))
                return image

    cache = Cache()
    settings = {"units": "%", **dict.fromkeys(("left", "top", "right", "bottom"), 150)}
    dialog = FrameDialog({"frame_settings": settings}, {"master": "master", "alpha": "alpha"},
                         (1000, 1000), cache, None)
    qtbot.addWidget(dialog)
    dialog.show()
    apply = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not apply.isEnabled()
    cache.ready = True
    cache.updated.emit()
    qtbot.waitUntil(lambda: apply.isEnabled() and not dialog.preview._rect.isEmpty())
    assert dialog.status.text() == "4000 × 4000 pixels"
    canvas = dialog.preview.grab().toImage()
    point = dialog.preview._rect.topLeft().toPoint() + QPoint(20, 20)
    assert canvas.pixelColor(point) == QColor("#38a85a")


def test_malformed_preset_leaves_selected_approvals_untouched(tmp_path, qtbot, monkeypatch):
    import json

    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, photo_ids=("A", "B", "D"))
    view.grid.selectAll()
    view.approve_all.trigger()
    qtbot.waitUntil(lambda: len(save_snapshot(view.state)) == 3)
    old_approvals = save_snapshot(view.state)
    before = {key: row["job"]["revision"] for key, row in view.state["photos"].items()}

    path = tmp_path / "broken.json"
    path.write_text(json.dumps({"version": 1, "settings": {
        "surface_settings": {"floor_scuffs": .7}, "frame_settings": {"left": "bad"},
    }}))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, error: errors.append(error))
    monkeypatch.setattr(view, "_choose_setting_groups", lambda _, settings: settings)
    view.load_preset.trigger()
    assert errors and "left" in errors[0].lower()
    assert {key: row["job"]["revision"] for key, row in view.state["photos"].items()} == before
    assert save_snapshot(view.state) == old_approvals


@pytest.mark.parametrize(("group", "settings"), (
    ("frame_settings", {"top": float("inf")}),
    ("frame_settings", {"right": True}),
    ("frame_settings", {"alignment": []}),
    ("frame_settings", {"aspect": 0}),
    ("frame_settings", {"units": "inches"}),
    ("surface_settings", {"floor_scuffs": None}),
    ("background_settings", {"mode": "replacement", "kind": "linear",
                             "stops": [[.1, .5, "#444444"], [float("nan"), .5, "#aaaaaa"]]}),
    ("background_settings", {"mode": "reference", "reference": "invalid"}),
))
def test_preset_rejects_invalid_settings(tmp_path, group, settings):
    import json

    from StudioBackdrop.app import presets

    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"version": 1, "settings": {group: settings}}))
    with pytest.raises(ValueError):
        presets.load(path)
