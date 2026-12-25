"""Remove receives the RGB of the preceding visible edit result."""

from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
import tifffile

from StudioBackdrop.app import formats, general_remove
from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.history import update_job
from StudioBackdrop.app.quick_render import render_revision
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke
from StudioBackdrop.tests.test_quick_render import _fixture, rotated_scene  # noqa: F401


@pytest.mark.parametrize("framing", [{}, {"left": 42}, {"left": 42, "angle": 9}],
                         ids=["unframed", "expanded", "rotated-expansion"])
def test_remove_receives_preceding_composited_rgb(tmp_path, rotated_scene, monkeypatch, framing):
    original, subject, shadow = rotated_scene
    uneven_light = 6500 * np.exp(-((np.arange(180) - 108) / 17)**2)
    original[:180, :37] -= uneven_light.astype(np.uint16)[:, None, None]
    job = _fixture(tmp_path, (original, subject, shadow))
    job["background_settings"] = {"mode": "cleanup"}
    if framing:
        job["frame_settings"] = {"extension_version": 2, **framing}
    initial = render_revision(job, tmp_path / "initial", None)
    cleanup_rgb = tifffile.imread(initial.get("source_master", initial["master"]))
    assert cleanup_rgb.shape == original.shape
    assert np.any(cleanup_rgb != original)
    frame = Frame.from_record(initial["frame"]) if framing else None
    extension = frame and frame.extends_source
    target = (0 if extension else 86, 112)
    monkeypatch.setattr(general_remove.models, "_verified", lambda *args: False)

    edits = []
    previous = initial

    def commit(tool, radius, name):
        nonlocal previous
        revision = len(edits) + 2
        draft = PendingStrokes()
        key = DraftKey((job["session_id"], job["photo_id"]), revision - 1, "Retouch", tool)
        assert draft.add(key, Stroke((target,), radius, 100, 0, 0))
        operation = draft.take(key)
        if extension:
            operation[f"{tool}_extension"] = True
        edits.append(operation)
        pending = update_job({**job, "revision": revision}, edits)
        events = []
        previous = render_revision(pending, tmp_path / name, None, previous,
                                   preview_callback=events.append)
        return pending, previous, events

    _, smooth, _ = commit("smooth", 96, "smooth")
    smooth_rgb = tifffile.imread(smooth["master"])
    assert not np.array_equal(smooth_rgb, tifffile.imread(initial["master"]))
    inputs = []

    def visible_rgb(image):
        if frame and frame.angle:
            return frame._warp(image, box=frame.envelope, border=cv.BORDER_REPLICATE)
        return image

    def inspect_input(image, matte, surfaces, edit, weight):
        inputs.append(visible_rgb(image).copy())
        if extension:
            generated = surfaces["generated"]
            assert np.any(generated & (weight > 0))
            assert np.any(~generated & (weight > 0))
        # A repeatable edit that makes stale RGB unmistakable in the next pass.
        output = image.copy()
        output[weight > 0, 2] += 127
        return output

    monkeypatch.setattr(general_remove, "apply", inspect_input)
    _, first, _ = commit("remove", 98, "first")
    final_job, second, previews = commit("remove", 98, "second")
    first_rgb = tifffile.imread(first["master"])
    final_rgb = tifffile.imread(second["master"])
    assert len(inputs) == 2
    np.testing.assert_array_equal(inputs[0], smooth_rgb)
    np.testing.assert_array_equal(inputs[1], first_rgb)
    assert np.any(final_rgb != first_rgb)
    assert len(previews) == 1
    np.testing.assert_array_equal(tifffile.imread(previews[0]["preview"]), final_rgb)
    exported = formats.encode(Path(second["master"]), {}, tmp_path / "export")
    np.testing.assert_array_equal(tifffile.imread(exported), final_rgb)

    replayed = render_revision(final_job, tmp_path / "cold" / "finished", None)
    np.testing.assert_array_equal(tifffile.imread(replayed["master"]), final_rgb)
