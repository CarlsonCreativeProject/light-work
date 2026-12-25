from concurrent.futures import Future
import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app import analysis, selection_queue as queue


def test_grid_selection_is_display_only():
    rgb = np.full((800, 400, 3), .5, np.float32)
    alpha = np.zeros(rgb.shape[:2], np.float32)
    alpha[150:650, 100:300] = 1
    before = alpha.copy()
    preview = cv.imdecode(np.frombuffer(analysis.selection_thumbnail(rgb, alpha), np.uint8), 1)
    assert preview.shape == (384, 192, 3)
    assert (preview[:, :, 2] > 200).any()
    np.testing.assert_array_equal(alpha, before)
    assert np.all(rgb == .5)


def test_prepared_mask_is_bound_to_verified_rendition(monkeypatch, tmp_path):
    job = dict(session_id="a", photo_id="b", revision=1, sha256="abc", input=str(tmp_path/"0.tif"))
    mask = np.ones((30, 40), np.float32)
    future = Future()
    future.set_result(("model", mask, {}))
    monkeypatch.setattr(queue, "_pending", (queue._key(job), future))
    for field in job:
        assert queue.take({**job, field: "other"}, "model", mask.shape) is None
    assert queue.take(job, "model", mask.shape)[0] is mask
    assert queue.take(job, "model", mask.shape) is None


@pytest.mark.parametrize("reason", ["model", "size", "exception", "memory"])
def test_unsafe_preparation_retries_normally(monkeypatch, reason):
    future = Future()
    if reason == "exception":
        future.set_exception(ValueError("read error"))
    else:
        future.set_result(None if reason == "memory" else ("v", np.zeros((1, 1)), {}))
    monkeypatch.setattr(queue, "_pending", (queue._key({}), future))
    assert queue.take({}, "new" if reason == "model" else "v", (2, 2) if reason == "size" else (1, 1)) is None
    assert queue._pending is None
