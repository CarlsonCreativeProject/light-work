import cv2 as cv
import numpy as np
import pytest
from studio_backdrop import image_io
from studio_backdrop.color import srgb

from StudioBackdrop.app import refine, views, worker
from StudioBackdrop.app.masks import apply_mask
from StudioBackdrop.app.review import reduce
from StudioBackdrop.tests.test_worker import make_job


@pytest.mark.parametrize("tool", ["lasso", "brush_selection"])
def test_gap(tmp_path, tool):
    shape = 96, 112
    rgb = np.full((*shape, 3), [44000, 46000, 49000], np.uint16)
    rgb[20:76, 40:48] = rgb[20:76, 54:62] = [55000, 14500, 10000]
    subject = np.zeros(shape, np.uint16)
    subject[20:76, 40:48] = subject[20:76, 54:62] = 65535
    subject[42:56, 46:56] = 65535  # The coarse matte bridges the finger gap.
    subject[42:56, 40:44] = 0    # Part of the first finger was also lost.
    mask = tmp_path / "subject.png"
    cv.imencode(".png", subject)[1].tofile(mask)
    job = make_job(tmp_path, rgb, profile=srgb())
    job.update(foreground_mask=str(mask), backdrop_box=[0, 0, 111, 95], quality="Fast")
    job["mask_edits"] = [{
        "kind": "lasso", "mask": "subject", "operation": "add", "visible": True,
        "points": [(12, 20), (22, 20), (22, 29), (12, 29)], "feather": 3,
    }]
    original = worker.render(job, tmp_path / "original")
    job = {**job, "alpha": original["alpha"]}
    old = image_io.mask(original["alpha"], shape)
    geometry = {"points": [(34, 36), (69, 36), (69, 61), (34, 61)], "feather": 4}
    if tool == "brush_selection":
        geometry = {"kind": tool, "strokes": ({
            "operation": "add", "points": ((43, 49, 1), (60, 49, 1)),
            "size": 27, "softness": .25,
        },)}
    selection = apply_mask(np.zeros(shape, np.float32), {
        "kind": "lasso", "operation": "add", **geometry,
    })
    recovered = refine.proposal(job, selection, "Recover Subject")
    cleared = refine.proposal(job, selection, "Recover Background")
    candidate = refine.proposal(job, selection, "Auto")
    outside = selection == 0
    assert np.all(recovered >= old) and np.all(cleared <= old)
    assert recovered[49, 41] > .99 and cleared[49, 51] < .01
    assert candidate[49, 41] > .99 and candidate[49, 51] < .01

    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": original})
    state = reduce(state, {**job, "type": "approve"})
    assert state["approvals"]
    initial_revision = state["photos"]["42"]["job"]["revision"]
    preview = views.RefinementPreview()
    ticket = preview.request(job, original["alpha"], geometry, "Auto")
    result = worker.refine_preview(ticket, tmp_path / "candidate")
    assert preview.publish(ticket, result)
    preview.reject()
    assert preview.accept() is None and state["approvals"]
    rejected_revision = state["photos"]["42"]["job"]["revision"]
    assert np.array_equal(candidate[outside], old[outside]) and rejected_revision == initial_revision

    latest = preview.request(job, original["alpha"], geometry, "Auto")
    assert not preview.publish(ticket, result)
    assert preview.publish(latest, result)
    accepted = preview.accept()
    state = reduce(state, {**job, "type": "edit", "mask_change": accepted})
    revised_job = state["photos"]["42"]["job"]
    result = worker.render(revised_job, tmp_path / "accepted")
    after = image_io.mask(result["alpha"], shape)
    assert revised_job["revision"] == initial_revision + 1
    assert not state["approvals"]
    assert after[24, 17] == old[24, 17] == 1
    assert np.allclose(after, candidate, atol=1 / 65535)
    assert np.array_equal(image_io.read(result["master"]).rgb[49, 41], rgb[49, 41])

    direct = old.copy()
    for count, expected in ((1, .75), (2, .9375)):
        current_alpha = tmp_path / f"current-{count}.png"
        cv.imencode(".png", np.rint(direct * 65535).astype(np.uint16))[1].tofile(current_alpha)
        ticket = preview.request(job, str(current_alpha), geometry, "Auto")
        path = tmp_path / f"direct-{count}"
        edit = worker.refine_preview(ticket, path, write_candidate=False)["edit"]
        assert sorted(item.name for item in path.iterdir()) == ["target.npy"]
        direct = apply_mask(direct, edit)
        assert direct[49, 41] == pytest.approx(expected, abs=1 / 65535)
        assert direct[49, 51] == pytest.approx(1 - expected, abs=1 / 65535)
        assert np.array_equal(direct[outside], old[outside])


def test_mask_tiles_preserve_single_source_pixel(tmp_path, qtbot):
    import tifffile
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    from StudioBackdrop.app.canvas import PhotoCanvas
    from StudioBackdrop.app.display import DisplayTarget

    shape = 72, 3600
    photo = str(tmp_path / "photo.tif")
    native = str(tmp_path / "native.tif")
    tifffile.imwrite(photo, np.zeros((*shape, 3), np.uint16), photometric="rgb", iccprofile=srgb())
    alpha = np.zeros(shape, np.uint16)
    alpha[36, 1800] = 65535
    tifffile.imwrite(native, alpha, photometric="minisblack")
    proxy = views._preview(native, 1800, "coverage")
    assert proxy.pixelColor(900, 18).red() < 80
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(420, 240)
    canvas.show()
    canvas.set_display(DisplayTarget(1, srgb()))
    canvas.opacity = 1
    for kind in ("coverage", "red"):
        canvas.set_source(
            "photo", 1, photo, proxy, QImage(), native_mask=(native, kind),
        )
        canvas.zoom_at(canvas.source_transform.map(QPointF(1800, 36)), 2)
        qtbot.waitUntil(lambda: canvas.displayed_revision == 1)
        frame = canvas.grab().toImage()
        center = canvas.source_transform.map(QPointF(1800.5, 36.5)).toPoint()
        neighbor = canvas.source_transform.map(QPointF(1799.5, 36.5)).toPoint()
        expected = (255, 255, 255) if kind == "coverage" else (255, 32, 32)
        assert frame.pixelColor(center).getRgb()[:3] == expected
        assert frame.pixelColor(neighbor).getRgb()[:3] == (0, 0, 0)
        canvas.toggle_zoom()


def test_visible_red_tiles_can_exceed_cache_limit(tmp_path, qtbot, monkeypatch):
    import tifffile
    from PySide6.QtGui import QImage

    from StudioBackdrop.app import canvas

    monkeypatch.setattr(canvas, "TILE", 32)
    monkeypatch.setattr(canvas, "TILE_LIMIT", 6)
    photo = str(tmp_path / "photo.tif")
    alpha = str(tmp_path / "mask.tif")
    tifffile.imwrite(photo, np.zeros((64, 64, 3), np.uint16), photometric="rgb", iccprofile=srgb())
    tifffile.imwrite(alpha, np.full((64, 64), 65535, np.uint16), photometric="minisblack")
    view = canvas.PhotoCanvas()
    qtbot.addWidget(view)
    view.resize(420, 240)
    view.show()
    view.set_source("photo", 1, photo, QImage(), QImage(), native_mask=(alpha, "red"))
    view.toggle_zoom()
    qtbot.waitUntil(lambda: view.displayed_revision == 1)
    assert len(view._tiles) == 8
