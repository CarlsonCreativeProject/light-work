import json
import os
from pathlib import Path
from time import sleep

import pytest
import numpy as np
import tifffile
from studio_backdrop.color import srgb

from StudioBackdrop.app import recovery, review
from StudioBackdrop.app.preferences import Preferences
from StudioBackdrop.app.scheduler import SessionQueue
from StudioBackdrop.tests.test_scheduler import publish, session
from StudioBackdrop.tests.test_window import render_review_fixture


def held_initial_render(job, attempt, stage_callback):
    root = Path(job["input"]).parent
    if job["photo_id"] == "A" and job["revision"] == 1:
        stage_callback("repair", None)
        while not (root / "release-initial").exists():
            sleep(0.015)
    if job.get("original_only") and (root / "hold-original").exists():
        while (root / "hold-original").exists():
            sleep(0.015)
    if not job.get("original_only") and (root / "hold-import").exists():
        stage_callback("repair", None)
        while (root / "hold-import").exists():
            sleep(0.015)
    return render_review_fixture(job, attempt, stage_callback)


def start_queue(qtbot, root, renderer=render_review_fixture, recovered=None):
    queue = SessionQueue(root, renderer=renderer, recovered=recovered)
    states, events, acknowledgments = [], [], []
    queue.state_changed.connect(states.append)
    queue.activity.connect(events.append)
    queue.revision_acknowledged.connect(acknowledgments.append)
    queue.start()
    qtbot.waitUntil(lambda: bool(states))
    return queue, states, events, acknowledgments


def test_stop_initial_is_durable_for_running_and_waiting_photos(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    publish(root / "incoming" / "0.json", jobs[0])
    publish(root / "incoming" / "1.json", jobs[1])
    hold = root / "input" / "hold-original"
    hold.touch()
    queue, states, events, acknowledgments = start_queue(qtbot, root, held_initial_render)
    try:
        qtbot.waitUntil(lambda: any(e["type"] == "stage" and e["stage"] == "repair" for e in events))
        queue.submit({"type": "pause"})
        queue.submit({"type": "stop_initial", "targets": {"A": 1, "B": 99, "C": 1},
                      "acknowledge_revision": True})
        qtbot.waitUntil(lambda: acknowledgments == ["A", "B", "C"])
        row = states[-1]["photos"]
        assert row["A"]["job"]["revision"] == 2 and review.is_plain_original(row["A"]["job"])
        assert row["C"]["job"]["revision"] == 2 and "sha256" not in row["C"]["job"]
        assert row["B"]["job"]["revision"] == 1 and review.can_stop_initial(states[-1], "B")
        qtbot.waitUntil(lambda: any(e["type"] == "start" and e.get("original_only") for e in events))
        assert not any(e["type"] == "start" and e["photo_id"] == "B" for e in events)
    finally:
        queue.close()

    recovered = recovery.recover(root, jobs[0]["catalog_id"])
    assert [row["job"].get("original_only") for row in recovered] == [True, None, True]
    assert "sha256" not in recovered[2]["job"]
    hold.unlink()
    queue, states, _, _ = start_queue(qtbot, root, held_initial_render, recovered=recovered)
    try:
        publish(root / "incoming" / "2.json", jobs[2])
        qtbot.waitUntil(lambda: all(row["result"] for row in states[-1]["photos"].values()), timeout=10000)
        rows = states[-1]["photos"]
        assert [rows[photo]["result"].get("original_only") for photo in "ABC"] == [True, None, True]
        assert not rows["A"]["can_reset"]
        assert not rows["C"]["revision_history"]["past"]
    finally:
        queue.close()


def test_batch_revert_invalidates_approval_and_preserves_undo_redo_and_reset(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    manifest = json.loads((root / "session.json").read_text())
    publish(root / "session.json", {**manifest, "background_default": "cleanup"})
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    queue, states, _, acknowledgments = start_queue(qtbot, root)

    def submit(kind, photo, **fields):
        job = row(photo)["job"]
        queue.submit({"type": kind, "photo_id": photo, "revision": job["revision"],
                      "session_id": job["session_id"], **fields})

    def row(photo):
        return states[-1]["photos"][photo]

    try:
        qtbot.waitUntil(lambda: all(row(photo)["result"] for photo in "ABC"), timeout=10000)
        submit("edit", "A", surface_settings={"wall_smoothing": .2})
        qtbot.waitUntil(lambda: row("A")["job"]["revision"] == 2 and bool(row("A")["result"]))
        submit("approve", "A")
        submit("approve", "B")
        qtbot.waitUntil(lambda: len(states[-1]["approvals"]) == 2)
        locked = (jobs[0]["session_id"], "B", 1)
        queue.submit({"type": "save_reviewed", "attempt_id": "fixture",
                      "snapshot": {locked: states[-1]["approvals"][locked]}})
        qtbot.waitUntil(lambda: locked in states[-1]["saving"])
        queue.submit({"type": "revert_original", "targets": {"A": 2, "B": 1, "C": 7},
                      "acknowledge_revision": True})
        qtbot.waitUntil(lambda: acknowledgments == ["A", "B", "C"])
        qtbot.waitUntil(lambda: row("A")["job"]["revision"] == 3 and bool(row("A")["result"]))
        assert review.is_plain_original(row("A")["job"]) and not row("A")["approval_method"]
        assert set(states[-1]["approvals"]) == {locked}
        assert locked in states[-1]["saving"] and row("C")["job"]["revision"] == 1
        assert row("A")["can_reset"] and not review.can_revert_original(states[-1], "A")

        queue.submit({"type": "receipt", "receipt": {**row("B")["job"], "attempt_id": "fixture",
                      "final_path": str(tmp_path / "B-Edit.tif")}})
        qtbot.waitUntil(lambda: locked in states[-1]["receipts"])
        queue.submit({"type": "revert_original", "targets": {"B": 1}, "acknowledge_revision": True})
        qtbot.waitUntil(lambda: acknowledgments == ["A", "B", "C", "B"])
        qtbot.waitUntil(lambda: row("B")["job"]["revision"] == 2 and bool(row("B")["result"]))
        assert locked in states[-1]["receipts"] and locked not in states[-1]["approvals"]
        assert review.is_plain_original(row("B")["job"]) and row("B")["status"] == "Needs Review"
        submit("undo", "B", mask_history=True)
        qtbot.waitUntil(lambda: row("B")["job"]["revision"] == 3)
        assert row("B")["status"] == "Needs Review" and not row("B")["job"].get("original_only")

        submit("undo", "A", mask_history=True)
        qtbot.waitUntil(lambda: row("A")["job"]["revision"] == 4)
        assert row("A")["job"]["surface_settings"] == {"wall_smoothing": .2}
        assert row("A")["job"]["background_settings"] == {"mode": "cleanup"}
        submit("edit", "A", mask_change={"action": "redo"})
        qtbot.waitUntil(lambda: row("A")["job"]["revision"] == 5)
        assert review.is_plain_original(row("A")["job"])
        submit("reset", "A")
        qtbot.waitUntil(lambda: row("A")["job"]["revision"] == 6)
        assert row("A")["job"]["background_settings"] == {"mode": "cleanup"}
        assert "surface_settings" not in row("A")["job"] and "original_only" not in row("A")["job"]
    finally:
        queue.close()


def test_undo_discards_running_original_without_releasing_its_previous_checkpoint(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    (root / "input" / "release-initial").touch()
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    queue, states, events, _ = start_queue(qtbot, root, held_initial_render)
    hold = root / "input" / "hold-original"

    def current():
        return states[-1]["photos"]["A"]

    try:
        qtbot.waitUntil(lambda: all(row["result"] for row in states[-1]["photos"].values()), timeout=10000)
        previous_master = current()["result"]["master"]
        hold.touch()
        queue.submit({"type": "revert_original", "targets": {"A": 1}})
        qtbot.waitUntil(lambda: any(e["type"] == "start" and e.get("original_only") for e in events))
        queue.submit({"type": "undo", "photo_id": "A", "revision": 2,
                      "session_id": jobs[0]["session_id"], "mask_history": True})
        qtbot.waitUntil(lambda: current()["job"]["revision"] == 3)
        qtbot.waitUntil(lambda: any(e["type"] == "finish" and e.get("original_only") for e in events))
        assert current()["result"]["master"] == previous_master and Path(previous_master).is_file()
        assert not current()["job"].get("original_only")
    finally:
        hold.unlink(missing_ok=True)
        queue.close()

    recovered = recovery.recover(root, jobs[0]["catalog_id"])
    assert recovered[0]["job"]["revision"] == 3
    assert recovered[0]["checkpoint"]["result"]["master"] == previous_master


def test_stop_accepts_an_initial_result_that_finishes_before_the_click_is_handled(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    queue, states, _, acknowledgments = start_queue(qtbot, root)

    def row(photo):
        return states[-1]["photos"][photo]

    try:
        qtbot.waitUntil(lambda: all(row(photo)["job"].get("sha256") for photo in "AB"))
        # The UI captured revisions while both rows were pending. The worker
        # finished first, so the same revision is now a completed import.
        stopped = {"type": "stop_initial", "targets": {"A": 1, "B": 1},
                   "acknowledge_revision": True}
        qtbot.waitUntil(lambda: all(row(photo)["result"] for photo in "AB"), timeout=10000)
        queue.submit(stopped)
        qtbot.waitUntil(lambda: acknowledgments == ["A", "B"])
        assert all(review.is_plain_original(row(photo)["job"]) for photo in "AB")
        qtbot.waitUntil(lambda: all(row(photo)["result"] for photo in "ABC"), timeout=10000)
        assert not row("C")["job"].get("original_only")
        assert all(not row(photo)["can_reset"] for photo in "AB")
    finally:
        queue.close()


def test_perform_import_processing_resumes_from_original_and_sets_reset_baseline(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    manifest = json.loads((root / "session.json").read_text())
    publish(root / "session.json", {**manifest, "background_default": "cleanup"})
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    (root / "input" / "release-initial").touch()
    queue, states, events, _ = start_queue(qtbot, root, held_initial_render)
    hold = root / "input" / "hold-import"

    def row():
        return states[-1]["photos"]["A"]

    def revision(kind, **fields):
        job = row()["job"]
        queue.submit({"type": kind, "session_id": job["session_id"], "photo_id": "A",
                      "revision": job["revision"], **fields})

    try:
        qtbot.waitUntil(lambda: row()["result"] is not None)
        queue.submit({"type": "revert_original", "targets": {"A": 1}})
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"]))
        revision("edit", surface_settings={"wall_smoothing": .2})
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and bool(row()["result"]))
        original_master = row()["result"]["master"]
        revision("approve")
        qtbot.waitUntil(lambda: row()["approval_method"] == "manual")
        hold.touch()
        queue.submit({"type": "perform_import_processing", "targets": {"A": 3}})
        qtbot.waitUntil(lambda: any(e["type"] == "stage" and e["revision"] == 4 for e in events))
        assert row()["job"]["background_settings"] == {"mode": "cleanup"}
        assert "original_only" not in row()["job"] and "surface_settings" not in row()["job"]
        assert not row()["approval_method"] and not states[-1]["approvals"]
    finally:
        queue.close()

    recovered = recovery.recover(root, jobs[0]["catalog_id"])
    assert recovered[0]["job"]["revision"] == 4 and "checkpoint" not in recovered[0]
    assert not recovered[0]["job"].get("original_only")
    hold.unlink()
    queue, states, _, _ = start_queue(qtbot, root, held_initial_render, recovered=recovered)
    try:
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 4 and bool(row()["result"]))
        new_baseline = row()["result"]["master"]
        assert not row()["can_reset"]
        revision("undo", mask_history=True)
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 5)
        assert row()["job"]["original_only"] and row()["result"]["master"] == original_master
        revision("reset")
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 6)
        assert row()["result"]["master"] == new_baseline
    finally:
        queue.close()


def test_stop_running_import_rerun_terminates_worker_and_pins_original(tmp_path, qtbot):
    root, jobs = session(tmp_path)
    (root / "input" / "release-initial").touch()
    publish(root / "incoming" / "0.json", jobs[0])
    queue, states, events, _ = start_queue(qtbot, root, held_initial_render)

    def row():
        return states[-1]["photos"]["A"]

    try:
        qtbot.waitUntil(lambda: row()["result"] is not None)
        queue.submit({"type": "revert_original", "targets": {"A": 1}})
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"]))
        (root / "input" / "hold-import").touch()
        queue.submit({"type": "perform_import_processing", "targets": {"A": 2}})
        qtbot.waitUntil(lambda: any(e["type"] == "stage" and e["revision"] == 3 for e in events))
        pid = next(e["pid"] for e in events if e["type"] == "start" and e["revision"] == 3)
        queue.submit({"type": "stop_initial", "targets": {"A": 3}})
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 4 and bool(row()["result"]))
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert review.is_plain_original(row()["job"]) and not row()["can_reset"]
        baseline = row()["result"]["master"]
        job = row()["job"]
        queue.submit({"type": "edit", **job, "surface_settings": {"wall_smoothing": .2}})
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 5 and bool(row()["result"]))
        assert row()["can_reset"]
        queue.submit({"type": "reset", **row()["job"]})
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 6)
        assert row()["result"]["master"] == baseline and review.is_plain_original(row()["job"])
    finally:
        queue.close()


def test_revert_and_reset_undo_and_redo_exact_checkpoints_across_recovery(tmp_path, qtbot):
    preferences = Preferences()
    settings = preferences.load()
    settings.analysis_checkpoints = 1
    settings.manual_undo_limit = 2
    preferences.save(settings)
    root, jobs = session(tmp_path)
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    queue, states, events, _ = start_queue(qtbot, root)

    def snapshot(photo="A"):
        row = states[-1]["photos"][photo]
        return {field: {key: value for key, value in row[field].items() if key != "revision"}
                for field in ("job", "result")}

    def ready(revision):
        row = states[-1]["photos"]["A"]
        return row["job"]["revision"] == revision and bool(row["result"])

    def action(kind, **fields):
        job = states[-1]["photos"]["A"]["job"]
        queue.submit({"type": kind, **job, **fields})
        qtbot.waitUntil(lambda: ready(job["revision"] + 1))

    try:
        qtbot.waitUntil(lambda: all(row["result"] for row in states[-1]["photos"].values()), timeout=10000)
        baseline, neighbor = snapshot(), snapshot("B")
        action("edit", surface_settings={"wall_smoothing": .2})
        edited = snapshot()
        queue.submit({"type": "revert_original", "targets": {"A": 2}})
        qtbot.waitUntil(lambda: ready(3))
        original = snapshot()
        assert original["job"].get("original_only")
        assert len({state["result"]["master"] for state in (baseline, edited, original)}) == 3

        action("reset")
        assert snapshot() == baseline
        action("undo", mask_history=True)
        assert snapshot() == original
        action("undo", mask_history=True)
        assert snapshot() == edited
        assert states[-1]["photos"]["A"]["revision_history"] == {
            "past": False, "future": True, "checkpoints": {"current": 2, "future": 3},
        }
        assert snapshot("B") == neighbor
        assert sum(event["type"] == "start" for event in events) == 5
    finally:
        queue.close()

    recovered = recovery.recover(root, jobs[0]["catalog_id"])
    queue, states, events, _ = start_queue(qtbot, root, recovered=recovered)
    try:
        assert ready(6) and snapshot() == edited
        action("edit", mask_change={"action": "redo"})
        assert snapshot() == original
        action("edit", mask_change={"action": "redo"})
        assert snapshot() == baseline
        assert snapshot("B") == neighbor
        assert not any(event["type"] == "start" for event in events)
    finally:
        queue.close()


def controlled_subject_render(job, attempt, stage_callback):
    if review.is_plain_original(job):
        root = Path(job["input"]).parent
        (root / f"subject-{job['photo_id']}.pid").write_text(str(os.getpid()))
        stage_callback("matte", .1)
        until = root / f"release-{job['photo_id']}"
        while not until.exists():
            sleep(.02)
    return render_review_fixture(job, attempt, stage_callback)


class DeferredOriginalQueue(SessionQueue):
    """Exercise production dispatch with a separately controlled worker fixture."""

    def _prime_worker(self):
        pass

    def _launch_worker(self, renderer, job, attempt):
        return super()._launch_worker(controlled_subject_render, job, attempt)


def start_deferred_queue(qtbot, root, *, recovered=None):
    queue = DeferredOriginalQueue(root, recovered=recovered, max_workers=2)
    states, events = [], []
    queue.state_changed.connect(states.append)
    queue.activity.connect(events.append)
    queue.submit({"type": "pause"})
    queue.start()
    qtbot.waitUntil(lambda: bool(states))
    return queue, states, events


def verified_original_fixture(tmp_path):
    root, jobs = session(tmp_path)
    for index, job in enumerate(jobs):
        tifffile.imwrite(job["input"], np.full((48, 64, 3), 2_000 * (index + 1), dtype=np.uint16),
                         photometric="rgb", iccprofile=srgb())
    return root, jobs


def test_verified_stop_commits_pinned_tiff_and_prepares_subject_without_changing_approval(tmp_path, qtbot):
    root, jobs = verified_original_fixture(tmp_path)
    publish(root / "incoming/0.json", jobs[0])
    queue, states, events = start_deferred_queue(qtbot, root)

    def rows():
        return states[-1]["photos"]

    try:
        qtbot.waitUntil(lambda: bool(rows()["A"]["job"].get("sha256")))
        queue.submit({"type": "stop_initial", "targets": {photo: 1 for photo in "ABC"}})
        qtbot.waitUntil(lambda: bool(rows()["A"]["result"]))
        assert rows()["B"]["result"] is None
        job, original = rows()["A"]["job"], rows()["A"]["result"]
        assert original == review.deferred_original_result(job)
        assert original["master"] == jobs[0]["input"] and "alpha" not in original
        queue.submit({"type": "approve", **job})
        qtbot.waitUntil(lambda: rows()["A"]["status"] == "Reviewed")
        publish(root / "incoming/1.json", jobs[1])
        qtbot.waitUntil(lambda: bool(rows()["B"]["result"]))
        assert rows()["B"]["result"]["master"] == jobs[1]["input"]
        assert not any(event["type"] in {"start", "stage", "finish"} for event in events)
    finally:
        queue.close()

    recovered = recovery.recover(root, jobs[0]["catalog_id"])
    queue, states, events = start_deferred_queue(qtbot, root, recovered=recovered)
    try:
        assert rows()["A"]["result"] == original and rows()["A"]["status"] == "Reviewed"
        assert review.can_perform_import_processing(states[-1], "A")
        previous_approval = review.save_snapshot(states[-1])
        (root / "input/release-A").touch()
        queue.submit({**job, "type": "prepare_subject"})
        qtbot.waitUntil(lambda: not rows()["A"]["result"].get("deferred_subject"))
        result = rows()["A"]["result"]
        assert Path(result["alpha"]).is_file()
        assert result["master"] == original["master"]
        assert result["approved_master_sha256"] == original["approved_master_sha256"]
        assert rows()["A"]["status"] == "Reviewed" and rows()["A"]["job"] == job
        assert not rows()["A"]["can_reset"] and not rows()["A"]["revision_history"]["past"]
        assert review.save_snapshot(states[-1]) == previous_approval
        assert not any(event["type"] in {"start", "stage", "finish"} for event in events)
    finally:
        queue.close()
    recovered = recovery.recover(root, jobs[0]["catalog_id"])
    assert recovered[0]["checkpoint"]["result"] == result
    assert recovered[0]["approval_method"] == "manual"


def test_opened_subject_preempts_background_at_the_effective_worker_limit(tmp_path, qtbot, monkeypatch):
    from studio_backdrop import cli

    monkeypatch.setattr(cli, "safe_workers", lambda *_: 1)
    root, jobs = verified_original_fixture(tmp_path)
    for job in jobs:
        publish(root / "incoming" / f"{job['index']}.json", job)
    queue, states, events = start_deferred_queue(qtbot, root)
    first, opened = (root / "input" / f"subject-{photo}.pid" for photo in "AB")

    def rows():
        return states[-1]["photos"]

    try:
        queue.submit({"type": "stop_initial", "targets": {photo: 1 for photo in "ABC"}})
        qtbot.waitUntil(lambda: all(rows()[photo]["result"] for photo in "ABC"))
        queue.submit({"type": "resume"})
        qtbot.waitUntil(lambda: first.exists() and bool(first.read_text()))
        cancelled = int(first.read_text())
        queue.submit({**rows()["B"]["job"], "type": "prepare_subject"})
        qtbot.waitUntil(lambda: opened.exists() and bool(opened.read_text()))
        with pytest.raises(ProcessLookupError):
            os.kill(cancelled, 0)
        assert not any(event["type"] in {"start", "stage", "finish"} for event in events)
        opened_pid = int(opened.read_text())
        queue.submit({**rows()["B"]["job"], "type": "edit", "surface_settings": {"wall_smoothing": .2}})
        qtbot.waitUntil(lambda: rows()["B"]["job"]["revision"] == 3 and bool(rows()["B"]["result"]))
        assert rows()["B"]["result"]["surface_settings"] == {"wall_smoothing": .2}
        assert rows()["B"]["result"]["original_only"] and "alpha" in rows()["B"]["result"]
        with pytest.raises(ProcessLookupError):
            os.kill(opened_pid, 0)
        edited = rows()["B"]["result"]["master"]
        queue.submit({**rows()["B"]["job"], "type": "undo", "mask_history": True})
        qtbot.waitUntil(lambda: rows()["B"]["job"]["revision"] == 4)
        assert rows()["B"]["result"]["master"] == jobs[1]["input"]
        queue.submit({**rows()["B"]["job"], "type": "edit", "mask_change": {"action": "redo"}})
        qtbot.waitUntil(lambda: rows()["B"]["job"]["revision"] == 5)
        assert rows()["B"]["result"]["master"] == edited
        assert [(event["photo_id"], event["revision"]) for event in events if event["type"] == "start"] == [("B", 3)]
    finally:
        queue.close()
