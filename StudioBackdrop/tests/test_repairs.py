import numpy as np
import pytest

from StudioBackdrop.app.repairs import repair
from StudioBackdrop.app.cleanup import clean_regions


@pytest.mark.parametrize("kind", ("intelligent", "adaptive", "clone", "gradient"))
def test_repairs(kind):
    y, x = np.mgrid[:96, :112]
    clean = np.stack([12000 + x * 60 + y * 20 + offset for offset in (100, 300, 500)], axis=2)
    clean = clean.astype(np.uint16)
    target = (78 <= x) & (x <= 92) & (38 <= y) & (y <= 55)
    protected = (83 <= x) & (x <= 86) & (20 <= y) & (y <= 68)
    src = clean.copy()
    src[target] = 30000
    src[protected] = [60000, 3000, 45000]
    operation = {
        "kind": kind,
        "target": {"kind": "lasso", "points": [(78, 38), (92, 38), (92, 55), (78, 55)]},
        "source": [45 / 111, 46.5 / 95],
        "samples": [[60 / 111, 25 / 95], [90 / 111, 20 / 95], [94 / 111, 70 / 95]],
    }
    masks = {"subject": protected.astype(np.float32)}
    out = repair(src, masks, operation)
    hidden = repair(src, masks, {**operation, "visible": False})
    outside = ~target
    changed = target & ~protected
    target_error_after = np.abs(out[changed].astype(float) - clean[changed]).mean()
    target_error_before = np.abs(src[changed].astype(float) - clean[changed]).mean()
    assert np.array_equal(out[protected | outside], src[protected | outside])
    assert target_error_after < target_error_before and np.array_equal(hidden, src)
    assert out.dtype == src.dtype


def test_master_and_history(tmp_path):
    import cv2 as cv
    import imagecodecs
    from studio_backdrop import image_io

    from StudioBackdrop.app.review import reduce
    from StudioBackdrop.app.worker import render, repair_preview
    from StudioBackdrop.tests.test_worker import make_job

    y, x = np.mgrid[:96, :112]
    subject = (x - 50)**2 + (y - 45)**2 < 14**2
    rgb = np.full((96, 112, 3), 48000, np.uint16)
    rgb[subject] = [59000, 11000, 15000]
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    mask = tmp_path / "subject.png"
    cv.imencode(".png", subject.astype(np.uint8) * 255)[1].tofile(mask)
    job.update(foreground_mask=str(mask), floor_start=.65, backdrop_box=[0, 0, 111, 95])
    job["background_settings"] = {
        "mode": "replacement", "kind": "linear",
        "stops": [[0, .5, "#805030"], [1, .5, "#364d87"]],
    }
    original = render(job, tmp_path / "original")
    before = image_io.read(original["master"]).rgb
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": original})
    state = reduce(state, {**job, "type": "approve"})
    operation = {
        "kind": "clone", "source": [27 / 111, 30 / 95], "protect_subject": True,
        "target": {"kind": "lasso", "points": [(50, 45), (72, 45), (72, 55), (50, 55)]},
    }

    def edit(action, **fields):
        nonlocal state
        event = {"type": "undo", "mask_history": True} if action == "undo" else {
            "type": "edit", "mask_change": {"action": action, **fields},
        }
        current = state["photos"]["42"]["job"]
        state = reduce(state, {**current, **event})
        return state["photos"]["42"]["job"]

    edited = edit("add", edit=operation)
    assert not state["approvals"] and edited["revision"] == 2
    assert edited["repair_edits"][0]["visible"]
    result = render(edited, tmp_path / "edited")
    master = image_io.read(result["master"]).rgb
    outside = (x < 50) | (x > 72) | (y < 45) | (y > 55)
    assert np.array_equal(master[subject | outside], before[subject | outside])
    assert np.array_equal(master[49, 70], before[29, 36])
    assert not np.array_equal(master, before)
    preview = repair_preview(original, operation, tmp_path / "preview")
    assert np.array_equal(image_io.read(preview).rgb, master)
    hidden = edit("visibility", index=0)
    result = render(hidden, tmp_path / "hidden")
    assert np.array_equal(image_io.read(result["master"]).rgb, before)
    assert edit("undo")["repair_edits"][0]["visible"]
    assert not edit("redo")["repair_edits"][0]["visible"]
    assert edit("delete", index=0)["repair_edits"] == []


def unmasked_review(job, attempt, stage_callback):
    from PIL import Image
    from StudioBackdrop.tests.test_window import render_review_fixture

    result = render_review_fixture(job, attempt, stage_callback)
    Image.new("L", (64, 48), 0).save(result["alpha"])
    return result


def test_background_repair_records_native_coordinates_and_options(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QPointF, Qt
    from StudioBackdrop.tests.test_window import open_review

    window = open_review(tmp_path, qtbot, monkeypatch, renderer=unmasked_review)
    window.resize(960, 650)
    window._show_view("Retouch", start_id="B")
    qtbot.waitUntil(lambda: not window.canvas.image.isNull())
    window.retouch.set_mode("clean")
    window.retouch.set_tool("remove")
    window.retouch.set_option("size", 18)
    window.retouch.set_option("strength", 61)
    window.retouch.set_option("softness", 100)
    assert window.retouch.tool_values() == {"size": 18}

    def click(x, y):
        position = window.canvas.source_transform.map(QPointF(x, y)).toPoint()
        qtbot.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=position)

    click(13, 18)
    qtbot.keyClick(window.canvas, Qt.Key.Key_Escape)
    click(37, 39)
    window.retouch.set_option("size", 10)
    click(48, 44)
    assert not window.state["photos"]["B"]["job"].get("repair_edits")
    qtbot.keyClick(window.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: bool(window.state["photos"]["B"]["job"].get("repair_edits")))
    operation, = window.state["photos"]["B"]["job"]["repair_edits"]
    assert operation["kind"] == "remove_background"
    assert operation["smart_remove"] is True
    assert (operation["strength"], operation["softness"]) == (100, 0)
    first, second = operation["strokes"]
    assert len(first["points"]) == len(second["points"]) == 1
    assert first["points"][0] == pytest.approx((37, 39), abs=.2)
    assert second["points"][0] == pytest.approx((48, 44), abs=.2)
    assert (first["radius"], second["radius"]) == (9, 5)
    assert [(stroke["strength"], stroke["softness"]) for stroke in operation["strokes"]] == [
        (100, 0), (100, 0),
    ]
    rgb = np.full((48, 64, 3), 42000, np.uint16)
    defects = [(39, 37), (44, 48)]
    for y, x in defects:
        rgb[y, x] = 25000
    repaired = clean_regions(rgb, np.zeros(rgb.shape[:2], dtype=np.float32), {}, operation)
    for y, x in defects:
        assert repaired[y, x] == pytest.approx([42000] * 3, abs=100)


def test_clone_transform_and_fractional_protection():
    y, x = np.mgrid[:48, :64]
    rgb = np.stack((500 * x, 500 * y, 250 * (x + y)), axis=-1).astype(np.uint16)
    subject = np.zeros((48, 64), np.float32)
    subject[30, 41] = .5
    operation = {
        "kind": "clone", "source": [10 / 63, 10 / 47], "anchor": [40 / 63, 30 / 47],
        "rotation": 90, "scale": 2, "opacity": .5,
        "target": {"kind": "lasso", "points": [(38, 28), (44, 28), (44, 32), (38, 32)]},
    }
    result = repair(rgb, {"subject": subject}, operation)
    assert np.array_equal(result[30, 42], np.rint((rgb[30, 42].astype(float) + rgb[9, 10]) / 2))
    expected = .75 * rgb[30, 41] + .25 * ((rgb[9, 10].astype(float) + rgb[10, 10]) / 2)
    assert np.array_equal(result[30, 41], np.rint(expected))


@pytest.mark.parametrize("kind", ["gradient", "clone"])
def test_degenerate_samples_rejected(kind):
    rgb = np.full((48, 64, 3), 25000, np.uint16)
    operation = {
        "kind": kind, "source": [0, 0], "samples": [[.1, .1], [.2, .2], [.3, .3]],
        "target": {"kind": "lasso", "points": [(38, 28), (44, 28), (44, 32), (38, 32)]},
    }
    with pytest.raises(ValueError, match="separation|outside"):
        repair(rgb, {}, operation)


def test_selection_smooth_preserves_correlated_grain_and_the_subject():
    import cv2 as cv

    y, x = np.mgrid[:220, :350]
    grain = np.random.default_rng(711).normal(size=x.shape).astype(np.float32)
    grain = cv.GaussianBlur(grain, (0, 0), .68)
    grain *= 1100 / grain.std()
    blotch = 6500 * np.exp(-((x - 186) / 53)**2 - ((y - 125) / 5)**2)
    colors = np.rint((37000 + grain + y - blotch)[..., None] + [0, 400, 1000]).astype(np.uint16)
    subject = x < 80
    colors[subject] = [56000, 8400, 22000]
    operation = {"kind": "smooth", "target": {
        "kind": "lasso", "points": [(75, 50), (310, 50), (310, 190), (75, 190)],
        "feather": 16,
    }}
    rendered = repair(colors, {"subject": subject.astype(np.float32)}, operation)
    probe = np.s_[78:105, 140:245]
    residual = (rendered[..., 0].astype(np.float32) - 37000 - y)[probe]
    assert .85 < residual.std() / grain[probe].std() < 1.15
    assert np.corrcoef(residual.ravel(), grain[probe].ravel())[0, 1] > .95
    assert rendered[125, 186, 0] > colors[125, 186, 0] + 3500
    np.testing.assert_array_equal(colors[subject | (y < 50)], rendered[subject | (y < 50)])
