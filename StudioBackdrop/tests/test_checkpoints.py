import hashlib
import time
from pathlib import Path

from StudioBackdrop.app.history import RevisionStore
from StudioBackdrop.app.recovery import recover
from StudioBackdrop.app.scheduler import SessionQueue
from StudioBackdrop.tests.test_scheduler import publish, session


def test_manual_limit_keeps_cumulative_edits_and_reopens(tmp_path):
    store = RevisionStore(tmp_path)
    store.record("A", 1, "analysis", {"edits": []})
    for count in range(1, 22):
        store.record("A", count + 1, "manual", {"edits": list(range(count))})
    store.record("B", 1, "analysis", {"edits": ["B"]})
    store = RevisionStore(tmp_path)
    for count in reversed(range(1, 21)):
        assert store.restore("A", -1)["edits"] == list(range(count))
    assert store.restore("A", -1) is None
    assert store.current("B")["edits"] == ["B"]
    assert store.restore("A", 1)["edits"] == [0, 1]
    store.record("A", 44, "manual", {"edits": [0, 1, "different"]})
    assert store.restore("A", 1) is None


def test_custom_undo_limit_preserves_photo_and_redo(tmp_path):
    store = RevisionStore(tmp_path, manual_undo_limit=2)
    store.record("A", 1, "analysis", {"edits": []})
    store.record("B", 1, "analysis", {"edits": ["B"]})
    for count in range(1, 5):
        store.record("A", count + 1, "manual", {"edits": list(range(count))})
    store = RevisionStore(tmp_path, manual_undo_limit=2)
    assert store.current("A")["edits"] == [0, 1, 2, 3]
    assert store.restore("A", -1)["edits"] == [0, 1, 2]
    assert store.restore("A", -1)["edits"] == [0, 1]
    assert store.restore("A", -1) is None
    assert store.restore("A", 1)["edits"] == [0, 1, 2]
    assert store.current("B")["edits"] == ["B"]


def test_analysis_checkpoint_limit_and_recovery(tmp_path):
    store = RevisionStore(tmp_path, analysis_checkpoints=2)
    for revision, quality in enumerate(("Fast", "Balanced", "Maximum"), 1):
        store.record("A", revision, "analysis", {"quality": quality})
    assert store.restore("A", -1)["quality"] == "Balanced"
    assert store.restore("A", -1) is None
    store = RevisionStore(tmp_path, analysis_checkpoints=2)
    assert store.current("A")["quality"] == "Balanced"
    assert store.restore("A", 1)["quality"] == "Maximum"


def checkpoint_renderer(job, attempt, stage):
    quality = job.get("surface_settings", {}).get("test_label", "Balanced")
    if quality == "Fast":
        stage("held", 0)
        while True:
            time.sleep(0.05)
    attempt.mkdir()
    artifacts = {}
    for key in ("master", "alpha", "diagnostics"):
        path = attempt / key
        path.write_text(quality)
        artifacts[key] = str(path)
    return {
        **job, **artifacts, "sha256": hashlib.sha256(b"A").hexdigest(),
        "warnings": [], "timings": {},
    }


def _checkpoint_retry_renderer(job, attempt, stage):
    if job["revision"] == 1:
        raise ValueError("First render failed")
    return checkpoint_renderer(job, attempt, stage)


def test_queue_restores_exact_pixels_without_analysis_and_ignores_canceled_attempt(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    publish(root / "incoming" / "0.json", jobs[0])
    engine = SessionQueue(root, renderer=checkpoint_renderer)
    states, events = [], []
    engine.state_changed.connect(states.append)
    engine.activity.connect(events.append)

    def row():
        return states[-1]["photos"]["A"] if states else {}

    def submit(**settings):
        engine.submit({"type": "edit", **row()["job"], **settings})

    def rendered(quality):
        result = row().get("result")
        return result and Path(result["master"]).read_text() == quality

    engine.start()
    try:
        qtbot.waitUntil(lambda: bool(rendered("Balanced")), timeout=5000)
        balanced = row()["result"]["master"]
        submit(surface_settings={"test_label": "Maximum"})
        qtbot.waitUntil(lambda: bool(rendered("Maximum")), timeout=5000)
        maximum = row()["result"]["master"]
        submit(mask_change={"action": "undo"})
        qtbot.waitUntil(lambda: bool(rendered("Balanced")), timeout=5000)
        assert row()["job"]["revision"] == 3
        assert row()["result"]["master"] == balanced
        submit(surface_settings={"test_label": "Fast"})
        qtbot.waitUntil(lambda: any(e.get("stage") == "held" for e in events), timeout=5000)
        submit(mask_change={"action": "undo"})
        qtbot.waitUntil(lambda: bool(rendered("Balanced")), timeout=5000)
        submit(mask_change={"action": "redo"})
        qtbot.waitUntil(lambda: bool(rendered("Maximum")), timeout=5000)
        assert row()["job"]["revision"] == 6
        assert row()["result"]["master"] == maximum
        assert sum(event["type"] == "start" for event in events) == 3
    finally:
        engine.close()

    recovered = recover(root, jobs[0]["catalog_id"])
    engine = SessionQueue(root, renderer=checkpoint_renderer, recovered=recovered)
    states.clear()
    events.clear()
    engine.state_changed.connect(states.append)
    engine.activity.connect(events.append)
    engine.start()
    try:
        qtbot.waitUntil(lambda: bool(rendered("Maximum")), timeout=5000)
        assert row()["status"] == "Needs Review"
        assert row()["job"]["revision"] == 6
        submit(mask_change={"action": "undo"})
        qtbot.waitUntil(lambda: bool(rendered("Balanced")), timeout=5000)
        assert row()["job"]["revision"] == 7
        assert not any(event["type"] == "start" for event in events)
    finally:
        engine.close()


def test_shared_scratch_base_survives_checkpoint_eviction_and_remount(tmp_path):
    from uuid import uuid4

    import pytest

    from StudioBackdrop.app.scratch import ScratchStore

    root, volume = tmp_path / "session", tmp_path / "disk"
    root.mkdir()
    volume.mkdir()
    scratch = ScratchStore(root, [volume])
    store = RevisionStore(root, analysis_checkpoints=2, scratch=scratch)

    def artifact():
        directory = scratch.reserve(root.name, "A", 0)
        attempt = directory / str(uuid4())
        attempt.mkdir(mode=0o700)
        path = attempt / "master"
        path.touch()
        scratch.release_reservation(directory)
        return path

    base, evicted, current = artifact(), artifact(), artifact()
    store.record("A", 1, "analysis", {"master": str(base), "preview": str(evicted)})
    store.record("A", 2, "analysis", {"master": str(base)})
    store.record("A", 3, "analysis", {"master": str(current)})
    assert base.exists()
    assert not evicted.parent.exists()

    away = tmp_path / "away"
    volume.rename(away)
    with pytest.raises(FileNotFoundError, match="Reconnect"):
        store.restore("A", -1)
    assert store.availability("A") == {"past": True, "future": False}

    remounted = tmp_path / "new-mount"
    away.rename(remounted)
    scratch = ScratchStore(root, [remounted])
    store = RevisionStore(root, analysis_checkpoints=2, scratch=scratch)
    assert Path(store.restore("A", -1)["master"]).is_relative_to(remounted)
    assert Path(store.restore("A", 1)["master"]).is_relative_to(remounted)


def test_recovery_does_not_reuse_an_interrupted_first_revision(tmp_path):
    root, jobs = session(tmp_path)
    publish(root / "incoming" / "0.json", jobs[0])
    RevisionStore(root).advance("A", 2)
    restored = recover(root, jobs[0]["catalog_id"])[0]
    assert restored["status"] == "ready"
    assert restored["job"]["revision"] == 3
    assert "checkpoint" not in restored


def test_reset_keeps_first_artifacts_after_history_eviction(tmp_path):
    from uuid import uuid4

    from StudioBackdrop.app.scratch import ScratchStore

    root, volume = tmp_path / "session", tmp_path / "disk"
    root.mkdir()
    volume.mkdir()
    scratch = ScratchStore(root, [volume])
    store = RevisionStore(root, analysis_checkpoints=1, scratch=scratch)
    directory = scratch.reserve(root.name, "A", 0)
    attempt = directory / str(uuid4())
    attempt.mkdir(mode=0o700)
    master = attempt / "master"
    master.write_bytes(b"first automatic render")
    scratch.release_reservation(directory)
    store.record("A", 1, "analysis", {
        "job": {"revision": 1}, "result": {"revision": 1, "master": str(master)},
    })
    assert not store.can_reset("A")
    for revision in range(2, 25):
        store.record("A", revision, "manual", {
            "job": {"revision": revision, "frame_settings": {"angle": revision}},
            "result": {"revision": revision, "master": "edited"},
        })
    assert master.read_bytes() == b"first automatic render"
    store = RevisionStore(root, analysis_checkpoints=1, scratch=scratch)
    assert store.can_reset("A")
    assert store.reset("A") == {
        "job": {"revision": 25}, "result": {"revision": 25, "master": str(master)},
    }
    assert not store.can_reset("A")
    assert store.restore("A", -1)["job"]["frame_settings"] == {"angle": 24}
    assert store.restore("A", 1)["result"]["master"] == str(master)
    assert store.release("A")
    assert not master.exists()


def test_legacy_reset_requires_a_surviving_first_render(tmp_path):
    store = RevisionStore(tmp_path)
    for photo, first_revision in (("original", 1), ("ambiguous", 3)):
        store.record(photo, first_revision, "analysis", {
            "job": {"revision": first_revision}, "result": {"revision": first_revision},
        })
        store.record(photo, first_revision + 1, "manual", {
            "job": {"revision": first_revision + 1, "surface_settings": {"test_label": "Edited"}},
            "result": {"revision": first_revision + 1},
        })
        index = store._read(photo)
        index.pop("baseline")
        store._write(photo, index)
    assert store.reset("original")["job"] == {"revision": 3}
    assert not store.can_reset("ambiguous")
    assert store.reset("ambiguous") is None


def test_queue_reset_restores_first_analysis_after_recovery(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    publish(root / "incoming" / "0.json", jobs[0])
    engine = SessionQueue(root, renderer=_checkpoint_retry_renderer)
    states, events = [], []
    engine.state_changed.connect(states.append)
    engine.activity.connect(events.append)

    def row():
        return states[-1]["photos"]["A"] if states else {}

    def submit(kind, **fields):
        engine.submit({"type": kind, **row()["job"], **fields})

    def wait_for_revision(revision):
        qtbot.waitUntil(lambda: (row().get("result") or {}).get("revision") == revision, timeout=5000)

    engine.start()
    try:
        qtbot.waitUntil(lambda: row().get("error") == "First render failed", timeout=5000)
        assert not row().get("can_reset")
        submit("retry")
        wait_for_revision(2)
        first = row()["result"]
        assert row()["can_reset"] is False
        submit("edit", surface_settings={"test_label": "Maximum"}, frame_settings={"angle": 4},
               mask_change={"action": "add", "edit": {"kind": "smooth_mask"}})
        wait_for_revision(3)
        edited = row()["result"]
        assert row()["can_reset"] is True
        submit("approve")
        qtbot.waitUntil(lambda: row()["status"] == "Reviewed", timeout=5000)
    finally:
        engine.close()


    recovered = recover(root, jobs[0]["catalog_id"])
    engine = SessionQueue(root, renderer=checkpoint_renderer, recovered=recovered)
    states.clear()
    events.clear()
    engine.state_changed.connect(states.append)
    engine.activity.connect(events.append)
    engine.start()
    try:
        wait_for_revision(3)
        assert row()["status"] == "Reviewed"
        assert row()["can_reset"] is True
        submit("reset")
        wait_for_revision(4)
        assert row()["result"] == {**first, "revision": 4}
        assert row()["job"] == {**jobs[0], "revision": 4, "sha256": first["sha256"]}
        assert row()["status"] == "Needs Review"
        assert row()["can_reset"] is False
        assert not states[-1]["approvals"]
        submit("undo", mask_history=True)
        wait_for_revision(5)
        assert row()["result"] == {**edited, "revision": 5}
        assert row()["can_reset"] is True
        submit("edit", mask_change={"action": "redo"})
        wait_for_revision(6)
        assert row()["result"] == {**first, "revision": 6}
        assert not any(event["type"] == "start" for event in events)
    finally:
        engine.close()


def test_retouch_reset_button_restores_current_photo_and_undo(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt

    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    photo = view.active_id

    def result():
        return view.state["photos"][photo]["result"] or {}

    first = result()["master"]
    assert not view.detail_reset.isEnabled()
    view._submit("edit", photo, surface_settings={"test_label": "Modified"})
    qtbot.waitUntil(lambda: result().get("revision") == 2 and view.detail_reset.isEnabled(), timeout=5000)
    edited = result()["master"]
    assert edited != first
    qtbot.mouseClick(view.detail_reset, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: result().get("master") == first, timeout=5000)
    assert not view.detail_reset.isEnabled()
    assert all(row["job"]["revision"] == 1 for identifier, row in view.state["photos"].items()
               if identifier != photo)
    view.undo_action.trigger()
    qtbot.waitUntil(lambda: result().get("master") == edited, timeout=5000)
