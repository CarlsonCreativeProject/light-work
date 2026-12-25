import hashlib
import json
import os
import signal
import time
from pathlib import Path
from uuid import uuid4

import pytest
from PySide6.QtCore import QTimer

from StudioBackdrop.app import scheduler
from StudioBackdrop.app.scheduler import SessionQueue


def publish(path, record):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(record), encoding="utf-8")
    staging.rename(path)


def session(tmp_path):
    root = tmp_path / str(uuid4())
    for directory in ("input", "incoming", "failures"):
        (root / directory).mkdir(parents=True)
    jobs = []
    for index, photo in enumerate("ABC"):
        path = root / "input" / f"{index}.tif"
        path.write_bytes(photo.encode())
        jobs.append(
            {
                "version": 1,
                "session_id": root.name,
                "catalog_id": str(tmp_path / "Catalog.lrcat"),
                "photo_id": photo,
                "copy_id": "original",
                "index": index,
                "source": str(tmp_path / f"{photo}.raw"),
                "input": str(path),
                "revision": 1,
            }
        )
    publish(
        root / "session.json",
        {
            "version": 1,
            "session_id": root.name,
            "catalog_id": jobs[0]["catalog_id"],
            "active_index": 0,
            "selection": jobs,
        },
    )
    return root, jobs


def controlled_render(job, attempt, stage_callback):
    if job["photo_id"] in "AC" and job["revision"] == 1:
        stage_callback("held", 0)
        release = attempt.parent / "release"
        while not release.exists():
            time.sleep(0.015)
    digest = hashlib.sha256(Path(job["input"]).read_bytes()).hexdigest()
    attempt.mkdir()
    artifacts = {}
    for key in ("master", "alpha", "diagnostics"):
        path = attempt / key
        path.write_text(key)
        artifacts[key] = str(path)
    return {**job, **artifacts, "sha256": digest, "warnings": [], "timings": {}}


@pytest.mark.parametrize("allow_overlap", [True, False])
def test_edit_of_finished_photo_during_held_import(tmp_path, qtbot, monkeypatch, allow_overlap):
    root, jobs = session(tmp_path)
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    monkeypatch.setattr(scheduler, "_can_overlap", lambda *args, **kwargs: allow_overlap)
    engine = SessionQueue(root, renderer=controlled_render)
    events, states = [], []
    engine.activity.connect(events.append)
    engine.state_changed.connect(states.append)

    def starts():
        return [(event["photo_id"], event["revision"]) for event in events if event["type"] == "start"]

    def release(photo):
        start = next(event for event in events if event["type"] == "start" and event["photo_id"] == photo)
        (Path(start["attempt"]).parent / "release").touch()

    engine.start()
    try:
        qtbot.waitUntil(lambda: starts() == [("A", 1)])
        release("A")
        qtbot.waitUntil(lambda: starts() == [("A", 1), ("B", 1), ("C", 1)])
        engine.submit({"type": "pause"})
        engine.submit({**jobs[1], "type": "edit", "surface_settings": {"wall_smoothing": .2}})
        qtbot.waitUntil(lambda: states[-1]["photos"]["B"]["job"]["revision"] == 2)
        assert len(starts()) == 3
        engine.submit({"type": "resume"})
        if allow_overlap:
            qtbot.waitUntil(lambda: bool(states[-1]["photos"]["B"]["result"]))
            assert not states[-1]["photos"]["C"]["result"]
        else:
            qtbot.wait(150)
            assert len(starts()) == 3
        release("C")
        qtbot.waitUntil(lambda: all(row["result"] for row in states[-1]["photos"].values()))
        assert starts() == [("A", 1), ("B", 1), ("C", 1), ("B", 2)]
    finally:
        engine.close()


def test_overlap_checks_cpu_and_available_memory(monkeypatch):
    import psutil
    from types import SimpleNamespace
    from StudioBackdrop.app import quick_render, worker

    monkeypatch.setattr(worker, "_tiff_format", lambda path: ((4000, 6000, 3),))
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=24 * 1024**3))
    job = {"input": "image.tif"}
    assert scheduler._can_overlap(job, job, None)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=10 * 1024**3))
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(
        memory_info=lambda: SimpleNamespace(rss=4 * 1024**3)))
    monkeypatch.setattr(quick_render, "_base_available", lambda base: True)
    edit = {**job, "repair_edits": [{"kind": "smooth_background"}]}
    prior = {"local_base": {"signature": "cached"}}
    assert scheduler._can_overlap(job, edit, prior, import_pid=1)
    assert not scheduler._can_overlap(job, edit, None, import_pid=1)
    assert not scheduler._can_overlap(job, edit, prior)

    def exited(pid):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(psutil, "Process", exited)
    assert not scheduler._can_overlap(job, edit, prior, import_pid=1)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert not scheduler._can_overlap(job, job, None)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * 1024**3))
    assert not scheduler._can_overlap(job, job, None)


def test_opened_stopped_photo_and_its_edit_share_the_interactive_slot(tmp_path, monkeypatch):
    from StudioBackdrop.app import review

    root, jobs = session(tmp_path)
    engine = SessionQueue(root)
    for job in jobs:
        job["sha256"] = hashlib.sha256(Path(job["input"]).read_bytes()).hexdigest()
    engine._state = review.reduce({}, {"type": "initialize", "jobs": jobs})
    rows = engine._state["photos"]
    for photo in "BC":
        job = review.original_job(rows[photo]["job"], 2)
        rows[photo].update(job=job, status="Needs Review", result=review.deferred_original_result(job))
    engine._subject_priority = "B"
    attempts = []

    def start(job, storage, *, subject_only):
        attempts.append((job["photo_id"], subject_only))
        engine._running[job["photo_id"]] = scheduler._Attempt(job, root, None, None, 0,
                                                              subject_only=subject_only)

    monkeypatch.setattr(engine, "_start_attempt", start)
    monkeypatch.setattr(engine, "_can_start_second", lambda *_: True)
    engine._schedule("A")
    engine._schedule(None)
    engine._schedule(None)
    assert attempts == [("B", True), ("A", False)]
    del engine._running["B"]
    engine._subject_priority = None
    engine._schedule(None)
    assert len(attempts) == 2
    engine._state = review.reduce(engine._state, {
        **rows["C"]["job"], "type": "edit", "surface_settings": {"wall_smoothing": .2},
    })
    engine._schedule(None)
    assert attempts[-1] == ("C", False)
    assert len(engine._running) == 2


def test_priority(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    engine = SessionQueue(root, renderer=controlled_render)
    events, states, errors, heartbeats = [], [], [], []
    engine.activity.connect(events.append)
    engine.state_changed.connect(states.append)
    engine.session_error.connect(errors.append)
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: heartbeats.append(1))
    timer.start()

    def starts():
        return [event for event in events if event["type"] == "start"]

    engine.start()
    try:
        qtbot.waitUntil(lambda: len(starts()) == 1, timeout=5000)
        engine.submit({"type": "prioritize", "photo_id": "C"})
        engine.submit({"type": "pause"})
        qtbot.waitUntil(lambda: any(e["type"] == "pause" for e in events))
        (Path(starts()[0]["attempt"]).parent / "release").touch()
        qtbot.waitUntil(lambda: states[-1]["photos"]["A"]["result"] is not None)
        qtbot.wait(120)
        starts_while_paused = len(starts()) - 1

        engine.submit({"type": "resume"})
        qtbot.waitUntil(lambda: len(starts()) == 2)
        engine.submit({"type": "pause"})
        qtbot.waitUntil(lambda: [e["type"] for e in events].count("pause") == 2)
        os.kill(starts()[1]["pid"], signal.SIGTERM)
        qtbot.waitUntil(lambda: states[-1]["photos"]["C"]["error"] is not None)
        engine.submit(
            {"type": "retry", "session_id": root.name, "photo_id": "C", "revision": 1}
        )
        engine.submit({"type": "resume"})
        qtbot.waitUntil(
            lambda: all(row["result"] for row in states[-1]["photos"].values()),
            timeout=5000,
        )
        assert [event["photo_id"] for event in starts()] == ["A", "C", "C", "B"]
        assert starts_while_paused == 0
        assert (
            starts()[2]["sha256"]
            == starts()[1]["sha256"]
            == hashlib.sha256(b"C").hexdigest()
        )
        assert heartbeats
        assert any(event.get("stage") == "held" for event in events)
        assert not errors
    finally:
        engine.close()
        timer.stop()


def test_manifest_mismatch_never_dispatches(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    publish(
        root / "incoming" / "0.json", {**jobs[0], "source": str(tmp_path / "other.raw")}
    )
    publish(root / "incoming" / "1.json", jobs[1])
    engine = SessionQueue(root, renderer=controlled_render)
    events, states = [], []
    engine.activity.connect(events.append)
    engine.state_changed.connect(states.append)
    engine.start()
    try:
        qtbot.waitUntil(
            lambda: bool(states) and states[-1]["photos"]["B"]["result"] is not None
        )
        assert states[-1]["photos"]["A"]["error"]
        assert [e["photo_id"] for e in events if e["type"] == "start"] == ["B"]
        assert not (root / "jobs" / "0.json").exists()
    finally:
        engine.close()


def test_cancel_running_attempt_continues_queue(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    for job in jobs[:2]:
        publish(root / "incoming" / f"{job['index']}.json", job)
    engine = SessionQueue(root, renderer=controlled_render)
    events, states = [], []
    engine.activity.connect(events.append)
    engine.state_changed.connect(states.append)
    engine.start()
    try:
        qtbot.waitUntil(lambda: any(event.get("stage") == "held" for event in events))
        engine.submit({"type": "cancel", "photo_id": "A"})
        qtbot.waitUntil(lambda: states[-1]["photos"]["B"]["result"] is not None)
        canceled = states[-1]["photos"]["A"]
        assert canceled["error"] == "Processing canceled"
        assert canceled["result"] is None
        assert not Path(events[0]["attempt"]).parent.exists()
        assert Path(jobs[0]["input"]).read_bytes() == b"A"
    finally:
        engine.close()


def test_host_failure_requires_new_lightroom_render(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    publish(root / "failures" / "0.json", {**jobs[0], "error": "Lightroom render failed"})
    engine = SessionQueue(root, renderer=controlled_render)
    states = []
    engine.state_changed.connect(states.append)
    engine.start()
    try:
        qtbot.waitUntil(lambda: bool(states) and states[-1]["photos"]["A"]["error"] is not None)
        row = states[-1]["photos"]["A"]
        assert "choose Open in Light Work again from Lightroom Classic" in row["error"]
        engine.submit({"type": "retry", **jobs[0]})
        engine.submit({"type": "mark_needs_review", **jobs[1]})
        qtbot.waitUntil(lambda: states[-1]["photos"]["B"].get("manual_hold", False))
        assert states[-1]["photos"]["A"]["job"]["revision"] == 1
    finally:
        engine.close()


def _probe_worker_environment(job, attempt, _stage):
    import tempfile

    return {
        "cwd": str(Path.cwd()),
        "temp": tempfile.gettempdir(),
        "pid": os.getpid(),
        "revision": job["revision"],
    }


def test_warm_worker_reuses_process_with_private_attempt_directories(tmp_path):
    from multiprocessing import get_context

    from StudioBackdrop.app.scheduler import _stop_process, _warm_worker

    context = get_context("spawn")
    output, child = context.Pipe()
    process = context.Process(target=_warm_worker, args=(child,), daemon=True)
    process.start()
    child.close()
    try:
        assert output.poll(10)
        assert output.recv() == "ready"
        for revision in (2, 3):
            directory = tmp_path / str(revision)
            directory.mkdir()
            output.send((_probe_worker_environment, {"revision": revision}, directory / "result"))
            assert output.poll(10)
            assert output.recv() == ("result", {
                "cwd": str(directory.resolve()),
                "temp": str(directory),
                "pid": process.pid,
                "revision": revision,
            })
            directory.rmdir()
        assert process.is_alive()
        output.close()
        process.join(5)
        assert process.exitcode == 0
    finally:
        output.close()
        _stop_process(process)
