"""Quick local revisions must match full pipeline renders, including undo."""

import hashlib
from pathlib import Path

import cv2 as cv
import imagecodecs
import numpy as np
import pytest
from studio_backdrop import image_io

from StudioBackdrop.app import worker
from StudioBackdrop.tests.test_worker import make_job, rotated_scene  # noqa: F401


def _fixture(path, scene):
    rgb, fg, shadow = scene
    job = make_job(path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    for name, selection in (("foreground_mask", fg), ("shadow_mask", shadow)):
        mask = path / (name + ".png")
        mask.write_bytes(
            cv.imencode(".png", selection.astype(np.uint8) * 255)[1].tobytes()
        )
        job[name] = str(mask)
    job.update(floor_start=0.7, backdrop_box=[0, 0, 269, 219])
    return job


@pytest.mark.parametrize("background", [{}, {"mode": "cleanup"}])
def test_replay_and_undo_without_segmenting_again(tmp_path, rotated_scene, monkeypatch, background):  # noqa: F811
    from StudioBackdrop.app.quick_render import render_revision

    job = _fixture(tmp_path, rotated_scene)
    job["background_settings"] = background
    original = render_revision(job, tmp_path / "original", None)
    region = {"kind": "lasso", "points": [(90, 145), (218, 145), (218, 200), (90, 200)]}
    edits = [
        {"kind": kind, "target": region, "opacity": 0.65}
        for kind in ("smooth", "remove_shadow")
    ]
    twice = {**job, "revision": 3, "repair_edits": edits}
    expected = worker.render(twice, tmp_path / "slow")

    def unexpected(*args, **kwargs):
        pytest.fail("Local operation reran scene analysis")

    monkeypatch.setattr(worker.pipeline, "process", unexpected)
    stages = {}
    one = render_revision(
        {**job, "revision": 2, "repair_edits": edits[:1]},
        tmp_path / "one",
        stages.__setitem__,
        original,
    )
    two = render_revision(twice, tmp_path / "two", None, one)
    undo = render_revision(
        {**job, "revision": 4, "repair_edits": edits[:1]}, tmp_path / "undo", None, two
    )
    clear = render_revision(
        {**job, "revision": 5, "repair_edits": []}, tmp_path / "clear", None, undo
    )

    def pixels(result):
        return image_io.read(result["master"]).rgb

    assert not np.array_equal(pixels(original), pixels(one))
    assert not np.array_equal(pixels(one), pixels(two))
    np.testing.assert_array_equal(pixels(two), pixels(expected))
    np.testing.assert_array_equal(pixels(undo), pixels(one))
    np.testing.assert_array_equal(pixels(clear), pixels(original))
    assert set(stages) == {"repair", "write_verify"}
    assert clear["revision"] == 5 and two["revision"] == 3
    assert (
        two["approved_master_sha256"]
        == hashlib.sha256(Path(two["master"]).read_bytes()).hexdigest()
    )


def test_invalidated_plate_forces_full_replay(tmp_path, rotated_scene, monkeypatch):  # noqa: F811
    from StudioBackdrop.app.quick_render import render_revision

    job = _fixture(tmp_path, rotated_scene)
    original = render_revision(job, tmp_path / "original", None)
    edit = {
        "kind": "smooth",
        "target": {"kind": "lasso", "points": [(2, 3), (50, 5), (50, 50)]},
    }
    pending = {**job, "revision": 2, "repair_edits": [edit]}

    def full(*args, **kwargs):
        raise RuntimeError("full render requested")

    monkeypatch.setattr(worker, "render", full)
    for update in (
        {"quality": "Maximum"},
        {"photo_id": "other"},
        {"frame_settings": {"left": 10}},
        {"mask_edits": [{"mask": "subject"}]},
        {"surface_settings": {"shadow_density": 0}},
    ):
        with pytest.raises(RuntimeError, match="full render requested"):
            render_revision({**pending, **update}, tmp_path / "new", None, original)
    Path(original["master"]).write_bytes(b"not the verified master")
    with pytest.raises(RuntimeError, match="full render requested"):
        render_revision(pending, tmp_path / "new", None, original)


def test_an_existing_edit_stack_can_be_extended(tmp_path, rotated_scene, monkeypatch):  # noqa: F811
    from StudioBackdrop.app.quick_render import render_revision

    job = _fixture(tmp_path, rotated_scene)
    region = {"kind": "lasso", "points": [(90, 145), (218, 145), (218, 200), (90, 200)]}
    first = {"kind": "smooth", "target": region}
    job.update(repair_edits=[first], revision=2)
    base = render_revision(job, tmp_path / "base", None)
    pending = {**job, "revision": 3, "repair_edits": [first, first]}
    expected = worker.render(pending, tmp_path / "slow")

    def full(*args, **kwargs):
        raise RuntimeError("full render requested")

    monkeypatch.setattr(worker, "render", full)
    result = render_revision(pending, tmp_path / "repeat", None, base)
    np.testing.assert_array_equal(
        image_io.read(result["master"]).rgb, image_io.read(expected["master"]).rgb
    )
    altered = {**pending, "repair_edits": [{**first, "opacity": 0.3}, first]}
    with pytest.raises(RuntimeError, match="full render requested"):
        render_revision(altered, tmp_path / "altered", None, base)


def test_replay_diagnostics_exclude_hidden_ops(tmp_path, rotated_scene):  # noqa: F811
    import json
    from StudioBackdrop.app.quick_render import render_revision

    job = _fixture(tmp_path, rotated_scene)
    base = render_revision(job, tmp_path / "original", None)
    invalid = {"kind": "smooth", "target": {"kind": "lasso", "points": [(2, 3)]}}
    new = {
        **job,
        "revision": 2,
        "repair_edits": [{**invalid, "visible": False}, invalid],
    }
    result = render_revision(new, tmp_path / "next", None, base)
    diagnostics = json.loads(Path(result["diagnostics"]).read_text())
    assert result["warnings"][-1].startswith("Smooth 1 needs review")
    assert result["warnings"] == diagnostics["warnings"]
    assert result["timings"] == diagnostics["timings"]
    assert result["diagnostics"] != base["diagnostics"]


def test_replacement_bytes_affect_plate_identity(tmp_path):
    from StudioBackdrop.app.quick_render import _signature

    path = tmp_path / "plate.png"
    job = {"background_settings": {"kind": "image", "image": str(path)}}
    path.write_bytes(b"v1")
    stored = _signature(job, [])
    path.write_bytes(b"v2")
    assert _signature(job, []) != stored


def test_broken_quick_diagnostics_and_output(tmp_path, rotated_scene, monkeypatch):  # noqa: F811
    from StudioBackdrop.app.quick_render import render_revision

    job = _fixture(tmp_path, rotated_scene)
    base = render_revision(job, tmp_path / "base", None)
    pending = {
        **job,
        "revision": 2,
        "repair_edits": [
            {
                "kind": "smooth",
                "target": {"kind": "lasso", "points": [(2, 3), (50, 5), (50, 50)]},
            }
        ],
    }
    Path(base["diagnostics"]).write_text("broken")
    result = render_revision(pending, tmp_path / "recomputed", None, base)
    assert Path(result["diagnostics"]).is_file()
    write = image_io.write

    def wrong_compression(*args, **kwargs):
        write(*args, **{**kwargs, "compression": "deflate"})

    monkeypatch.setattr(image_io, "write", wrong_compression)
    bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="TIFF verification"):
        render_revision(
            {**pending, "revision": 3, "repair_edits": pending["repair_edits"] * 2},
            bad,
            None,
            result,
        )
    assert not bad.exists()
