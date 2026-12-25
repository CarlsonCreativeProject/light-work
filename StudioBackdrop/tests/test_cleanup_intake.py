"""Cleanup sessions inherit one automatic treatment without changing pinned inputs."""
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from StudioBackdrop.app import presets, recovery, scheduler
from StudioBackdrop.app.treatment import BackgroundTreatment
from StudioBackdrop.app.worker import render
from StudioBackdrop.tests.test_scheduler import publish, session
from StudioBackdrop.tests.test_treatment import make_scene
from StudioBackdrop.tests.test_window import open_review

CLEANUP = {"mode": "cleanup"}


def new_session(tmp_path):
    root, jobs = session(tmp_path)
    manifest = scheduler.load_manifest(root)
    publish(root / "session.json", {**manifest, "background_default": "cleanup"})
    return root, jobs


def test_cleanup_review_and_recovery(tmp_path, qtbot, monkeypatch):
    monkeypatch.setattr("StudioBackdrop.tests.test_window.session", new_session)
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert view.background_action is None
    assert view.surface_action.text() == "Background Cleanup…"
    for row in view.state["photos"].values():
        assert row["job"]["background_settings"] == CLEANUP
        assert row["result"]["background_settings"] == CLEANUP
    view.surface_action.trigger()
    assert view.surface_dialog.windowTitle() == "Background Cleanup"
    view.surface_dialog.reject()
    view.close()
    root = view._root
    rows = recovery.recover(root, scheduler.load_manifest(root)["catalog_id"])
    assert len(rows) == 3
    assert all(row["job"]["background_settings"] == CLEANUP for row in rows)


def test_interrupted_first_render_and_legacy_default(tmp_path):
    root, jobs = new_session(tmp_path)
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    rows = recovery.recover(root, jobs[0]["catalog_id"])
    assert all(row["job"]["background_settings"] == CLEANUP for row in rows)
    assert "background_settings" not in json.loads((root / "jobs/0.json").read_text())
    assert scheduler.initial_render_job({}, jobs[0]) == jobs[0]
    assert BackgroundTreatment({}).mode == "seamless"
    record = scheduler.load_manifest(root)
    publish(root / "session.json", {**record, "background_default": "replacement"})
    with pytest.raises(ValueError, match="manifest"):
        scheduler.load_manifest(root)


def test_cleanup_preset_and_tiff(tmp_path):
    path = tmp_path / "preset.json"
    presets.save(path, {"background_settings": CLEANUP})
    job, rgb, subject = make_scene(tmp_path, size=(185, 226), center=120, floor=True)
    result = render({**job, **presets.load(path)}, tmp_path / "cleanup", cache_plate=True)
    pixels = tifffile.imread(result["master"])
    assert pixels.dtype == np.uint16 and pixels.shape == rgb.shape
    assert np.array_equal(rgb[subject], pixels[subject])
    assert json.loads(Path(result["diagnostics"]).read_text())["background_mode"] == "cleanup"
