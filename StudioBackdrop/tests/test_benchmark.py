import shutil
from pathlib import Path

import numpy as np
import tifffile
from PIL import ImageCms

from StudioBackdrop.app import benchmark, scheduler, scratch
from StudioBackdrop.tests.test_scheduler import controlled_render, publish, session


def test_interaction_report_records_paint_and_inference_separately():
    probe = benchmark.InteractionProbe()
    probe.painted("stroke", 1, 1.012)
    probe.painted("warm_undo_redo", 2, 2.036)
    probe.painted("cold_restore", 3, 3.091)
    probe.painted("local_preview", 4, 4.188)
    report = probe.report({"initial": 1, "local_edit": 0, "undo_redo": 0, "reanalysis": 1})
    assert report["latency_ms"] == {
        "stroke": [12.0], "warm_undo_redo": [36.0],
        "cold_restore": [91.0], "local_preview": [188.0],
    }
    assert report["inference_calls"]["undo_redo"] == 0
    assert report["inference_calls"]["reanalysis"] == 1


def test_batch(tmp_path):
    report = benchmark.exercise(tmp_path, 150)
    assert report['total'] == 150
    assert report['exported'] == report['eligible_snapshot_ids']
    assert report['duplicate_count'] == report['stale_count'] == report['unapproved_count'] == 0
    assert report['injected'] == {
        'canceled': 10, 'failed': 10, 'retried': 20, 'edited': 10,
        'prioritized': 1, 'bulk_approvals': 1, 'save_failures': 1,
        'recovered_imports': 1, 'duplicate_replays': 110, 'stale_completions': 10,
    }
    assert len(report['exported']) == 110


def test_storage_dispatch_waits_and_automatically_recovers(tmp_path, qtbot, monkeypatch):
    root, jobs = session(tmp_path)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    for job in jobs[:2]:
        tifffile.imwrite(
            job["input"], np.zeros((192, 144, 3), dtype=np.uint16),
            photometric="rgb", iccprofile=profile, compression="deflate",
        )
        publish(root / 'incoming' / f"{job['index']}.json", job)
    disk_usage = shutil.disk_usage(root)
    space = [disk_usage.free]

    def free_space(path):
        assert path == root
        return disk_usage._replace(free=space[0])

    monkeypatch.setattr(scratch.shutil, 'disk_usage', free_space)
    engine = scheduler.SessionQueue(root, renderer=controlled_render)
    events, states = [], []
    engine.activity.connect(events.append)
    engine.state_changed.connect(states.append)
    engine.start()
    try:
        qtbot.waitUntil(lambda: any(event['type'] == 'start' for event in events))
        first = next(event for event in events if event['type'] == 'start')
        space[0] = scheduler._STORAGE_HEADROOM + scheduler._attempt_storage(jobs[1]) - 1
        (Path(first['attempt']).parent / 'release').touch()
        qtbot.waitUntil(lambda: any(event['type'] == 'storage_wait' for event in events))
        wait = next(event for event in events if event["type"] == "storage_wait")
        assert "Check or reconnect scratch disks" in wait["message"]
        assert states[-1]['photos']['A']['result']
        assert states[-1]['photos']['B']['status'] == 'Pending'
        assert states[-1]['photos']['B']['error'] is None
        assert Path(jobs[0]['input']).is_file() and Path(jobs[1]['input']).is_file()
        assert sum(event['type'] == 'start' for event in events) == 1
        space[0] = disk_usage.free
        qtbot.waitUntil(lambda: states[-1]['photos']['B']['result'] is not None)
        assert sum(event['type'] == 'storage_ready' for event in events) == 1
    finally:
        engine.close()


def test_storage_reserves_space_for_existing_worker_before_dispatching_second(tmp_path, qtbot, monkeypatch):
    from studio_backdrop import cli

    root, jobs = session(tmp_path)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    for job in jobs[:2]:
        tifffile.imwrite(
            job["input"], np.zeros((192, 144, 3), dtype=np.uint16),
            photometric="rgb", iccprofile=profile,
        )
        publish(root / "incoming" / f"{job['index']}.json", job)

    usage = shutil.disk_usage(root)
    reservation = scheduler._attempt_storage(jobs[0])
    monkeypatch.setattr(scratch.shutil, "disk_usage", lambda path: usage._replace(
        free=scheduler._STORAGE_HEADROOM + reservation,
    ))
    monkeypatch.setattr(cli, "safe_workers", lambda inputs, maximum, model: maximum)
    engine = scheduler.SessionQueue(root, renderer=controlled_render, max_workers=2)
    events, states = [], []
    engine.activity.connect(events.append)
    engine.state_changed.connect(states.append)

    engine.start()
    try:
        qtbot.waitUntil(lambda: any(event["type"] == "storage_wait" for event in events))
        first, = [event for event in events if event["type"] == "start"]
        assert first["photo_id"] == "A"
        assert states[-1]["photos"]["A"]["result"] is None
        assert states[-1]["photos"]["B"]["job"].get("sha256")
        (Path(first["attempt"]).parent / "release").touch()
        qtbot.waitUntil(lambda: states[-1]["photos"]["B"]["result"] is not None)
        assert [event["photo_id"] for event in events if event["type"] == "start"] == ["A", "B"]
    finally:
        engine.close()


def test_dispatch_accounts_for_successive_expanded_canvases(tmp_path):
    _, jobs = session(tmp_path)
    job = jobs[0]
    tifffile.imwrite(job["input"], np.zeros((120, 160, 3), np.uint16),
                     photometric="rgb", iccprofile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    original = scheduler._attempt_storage(job)
    job["committed_frames"] = [{"settings": {"right": 160}, "edit_count": 0}]
    expanded = scheduler._attempt_storage(job)
    assert expanded > original
    job["committed_frames"].append({"settings": {"right": 100, "units": "%"}, "edit_count": 0})
    assert scheduler._attempt_storage(job) >= expanded + 120*640*6
