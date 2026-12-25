import errno
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import tifffile
from lupa.lua51 import LuaRuntime

from StudioBackdrop.app import delivery


def _job(root, source, index):
    path = root / "input" / f"{index}.tif"
    master = root / f"master-{index}.tif"
    tifffile.imwrite(master, np.full((3, 4, 3), index, dtype=np.uint16), photometric="rgb")
    return {
        "session_id": root.name,
        "catalog_id": str(root.parent / "Demo.lrcat"),
        "photo_id": str(index + 10),
        "copy_id": "original" if index == 0 else str(index + 10),
        "index": index,
        "source": str(source),
        "input": str(path),
        "revision": 1,
        "master": str(master),
        "sha256": "0" * 64,
    }


def _host(root, jobs, *, plugin=None):
    lua = LuaRuntime(unpack_returned_tuples=True)
    g = lua.globals()
    g.plugin = str(plugin or Path(__file__).resolve().parents[1] / "Lightwork.lrplugin")
    g.root = str(root)
    g.catalogPath = jobs[0]["catalog_id"]
    g.session = root.name
    g.jobList = lua.table_from([lua.table_from(job) for job in jobs])
    g.child = lambda parent, name: str(Path(parent) / name)
    g.parent = lambda path: str(Path(path).parent)
    g.leaf = lambda path: Path(path).name
    g.stem = lambda path: Path(path).stem
    g.exists = lambda path: "file" if Path(path).is_file() else None
    g.files = lambda path: lua.table_from(sorted(map(str, Path(path).iterdir())))
    g.move = lambda source, target: bool(Path(source).rename(target))
    lua.execute("""
        package.path = plugin .. "/?.lua;" .. package.path
        local photoList = {}
        local photosById = {}
        stackTopByPhotoId = {}
        for index, job in ipairs(jobList) do
            local photo = {localIdentifier = tonumber(job.photo_id)}
            function photo:getRawMetadata(key)
                if key == "path" then return job.source end
                if key == "topOfStackInFolderContainingPhoto" then
                    return photosById[stackTopByPhotoId[job.photo_id]]
                end
            end
            photoList[index] = photo
            photosById[job.photo_id] = photo
        end
        counts = {}
        stacked = {}
        local items = {}
        local catalog = { getPath = function() return catalogPath end }
        function catalog:findPhotoByPath(path) return items[path] end
        function catalog:addPhoto(path, stack, position)
            assert(writing and not items[path])
            if stack then
                assert(position == "above" and stack.localIdentifier)
                stacked[path] = stack.localIdentifier
            end
            items[path] = {}
            counts[path] = (counts[path] or 0) + 1
            return items[path]
        end
        function catalog:withWriteAccessDo(name, callback)
            writing = true
            callback()
            writing = false
            return "executed"
        end
        local modules = {
            LrApplication = { activeCatalog = function() return catalog end },
            LrFileUtils = { exists = exists, move = function(source, target) return move(source, target) end,
                files = function(path)
                    local iterator, list, index = ipairs(files(path))
                    return function()
                        local key, value = iterator(list, index)
                        index = key
                        return value
                    end
                end },
            LrPathUtils = { child = child, parent = parent, leafName = leaf, removeExtension = stem },
            LrTasks = { pcall = pcall },
            LrExportSession = {},
        }
        function import(name) return assert(modules[name], name) end
        local importer = require("Import")
        function poll() importer.poll(root, session, jobList, photoList, importToken) end
    """)
    return g


@pytest.mark.parametrize("relative, accepted", [
    ("Photo-Edit.heic", True),
    ("Photo-Edit-2.heic", True),
    ("Photo-Edit.heif", False),
    ("Photo-Edit.HEIC", False),
    ("Photo-Edit-1.heic", False),
    ("Photo-Edit-02.heic", False),
    ("Other-Edit.heic", False),
    ("other/Photo-Edit.heic", False),
])
def test_import_heic_path_guards(tmp_path, relative, accepted):
    root = tmp_path / str(uuid4())
    (root / "import_requests").mkdir(parents=True)
    (root / "import_receipts").mkdir()
    job = _job(root, tmp_path / "Photo.CR3", 0)
    path = tmp_path / relative
    path.parent.mkdir(exist_ok=True)
    path.touch()
    # Exercise the plug-in's own checks even for requests Python would refuse to queue.
    request = {
        "request_id": uuid4().hex,
        **{key: job[key] for key in ("session_id", "catalog_id", "photo_id", "index", "revision")},
        "final_path": str(path),
    }
    (root / "import_requests" / f"{request['request_id']}.request").write_bytes(
        delivery._request_payload(request)
    )
    host = _host(root, [job])
    host.poll()
    receipt = delivery.read_receipt(root, request)
    assert receipt["ok"] is accepted
    if accepted:
        assert host.counts[str(path)] == 1
        assert host.stacked[str(path)] == int(job["photo_id"])
    else:
        assert "Invalid delivery path" in receipt["error"]
        assert host.counts[str(path)] is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires Apple ImageIO")
def test_heic_delivery_and_overwrite(tmp_path):
    from studio_backdrop.color import srgb

    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Photo.CR3"
    source.write_bytes(b"original")
    job = _job(root, source, 0)
    job["export_settings"] = {"codec": "heic"}
    master = Path(job["master"])
    host = _host(root, [job])
    previous = None
    for revision, value in enumerate((10000, 50000), start=1):
        tifffile.imwrite(master, np.full((64, 96, 3), value, dtype=np.uint16),
                         photometric="rgb", iccprofile=srgb())
        job["revision"] = revision
        job["approved_master_sha256"] = delivery._digest(master)
        final = delivery.publish(job, master)
        assert final == tmp_path / "Photo-Edit.heic"
        assert final.read_bytes() != previous
        previous = final.read_bytes()
        request = delivery.request_import(root, job, final)
        host.poll()
        receipt = delivery.read_receipt(root, request)
        assert delivery.confirmed_import(root, job, receipt)
        job["overwrite_receipt"] = receipt
    assert host.counts[str(final)] == 1
    assert source.read_bytes() == b"original"
    assert not (tmp_path / "Photo-Edit-2.heic").exists()


@pytest.fixture
def replacement(tmp_path):
    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Photo.CR3"
    source.write_bytes(b"original")
    (tmp_path / "Photo-Edit.tif").write_bytes(b"existing")
    job = _job(root, source, 0)
    master = Path(job["master"])
    final = delivery.publish(job, master)
    request = delivery.request_import(root, job, final)
    host = _host(root, [job])
    host.poll()
    receipt = delivery.read_receipt(root, request)
    assert receipt["ok"]
    tifffile.imwrite(master, np.ones((3, 4, 3), dtype=np.uint16), photometric="rgb")
    return root, {**job, "revision": 2, "overwrite_receipt": receipt}, final, host


def test_replace_confirmed_export_without_duplicate_import(replacement):
    root, job, final, host = replacement
    master = Path(job["master"])
    assert final.name == "Photo-Edit-2.tif"
    assert delivery.publish(job, master) == final
    assert delivery.publish(job, master) == final
    assert final.read_bytes() == master.read_bytes()
    assert Path(job["source"]).read_bytes() == b"original"
    assert (final.parent / "Photo-Edit.tif").read_bytes() == b"existing"
    request = delivery.request_import(root, job, final)
    host.poll()
    assert delivery.confirmed_import(root, job, delivery.read_receipt(root, request))
    assert host.counts[str(final)] == 1
    assert not (final.parent / "Photo-Edit-3.tif").exists()


@pytest.mark.parametrize("change", ["receipt", "request", "catalog", "format", "path", "file", "symlink", "inode"])
def test_refuse_unsafe_replacement_and_allow_numbered_copy(replacement, change):
    root, job, final, _ = replacement
    receipt = job["overwrite_receipt"]
    request_id = receipt["request_id"]
    if change == "receipt":
        (root / "import_receipts" / f"{request_id}.json").unlink()
    elif change == "request":
        (root / "import_requests" / f"{request_id}.request").write_bytes(b"wrong")
    elif change == "catalog":
        receipt["catalog_id"] = "other.lrcat"
    elif change == "format":
        job["export_settings"] = {"codec": "jpeg"}
        job["approved_master_sha256"] = delivery._digest(Path(job["master"]))
    elif change == "path":
        receipt["final_path"] = job["source"]
    elif change == "file":
        final.write_bytes(b"external edit")
    elif change == "inode":
        copy = final.with_name("copy.tif")
        copy.write_bytes(final.read_bytes())
        copy.replace(final)
    elif change == "symlink":
        target = final.with_name("external.tif")
        final.rename(target)
        final.symlink_to(target)
    before = final.read_bytes()
    master = Path(job["master"])
    with pytest.raises(ValueError):
        delivery.publish(job, master)
    assert final.read_bytes() == before
    assert Path(job["source"]).read_bytes() == b"original"
    assert not list(final.parent.glob(".lightwork-*.tmp"))
    job.pop("overwrite_receipt")
    job.pop("export_settings", None)
    assert delivery.publish(job, master).name == "Photo-Edit-3.tif"


@pytest.mark.parametrize("after_replace", [False, True])
def test_resume_interrupted_replacement(replacement, monkeypatch, after_replace):
    root, job, final, _ = replacement
    master = Path(job["master"])
    original = final.read_bytes()
    replace = os.replace

    def interrupt(source, target):
        if target == final:
            if after_replace:
                replace(source, target)
            raise OSError("Interrupted")
        replace(source, target)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(delivery.PublicationUncertain):
        delivery.publish(job, master)
    assert final.read_bytes() == (master.read_bytes() if after_replace else original)
    monkeypatch.setattr(os, "replace", replace)
    assert delivery.publish(job, master) == final
    assert final.read_bytes() == master.read_bytes()
    assert not list(final.parent.glob(".lightwork-*.tmp"))


def test_concurrent_replacements_cannot_reuse_a_stale_receipt(replacement):
    _, job, final, _ = replacement
    master = Path(job["master"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(delivery.publish, {**job, "revision": rev}, master) for rev in (2, 3)]
    assert sum(future.exception() is None for future in futures) == 1
    assert final.read_bytes() == master.read_bytes()


def test_numbered_journal_cannot_authorize_replacement(replacement, monkeypatch):
    root, job, final, _ = replacement
    original = final.read_bytes()
    master = Path(job["master"])
    numbered = {key: value for key, value in job.items() if key != "overwrite_receipt"}

    def interrupt(*args):
        raise OSError("Interrupted")

    monkeypatch.setattr(os, "link", interrupt)
    with pytest.raises(delivery.PublicationUncertain):
        delivery.publish(numbered, master)
    journal = delivery._journal_path(root, job)
    record = json.loads(journal.read_text())
    record.update(method="replace", number=2, final_path=str(final), overwrite_receipt=job["overwrite_receipt"])
    journal.write_text(json.dumps(record))
    with pytest.raises(delivery.PublicationUncertain, match="authorization"):
        delivery.publish(job, master)
    assert final.read_bytes() == original


def test_replacement_rechecks_destination_after_journaling(replacement, monkeypatch):
    root, job, final, _ = replacement
    write = delivery._write_journal

    def change_file(path, record):
        write(path, record)
        final.write_bytes(b"external edit")

    monkeypatch.setattr(delivery, "_write_journal", change_file)
    with pytest.raises(ValueError, match="changed"):
        delivery.publish(job, Path(job["master"]))
    assert final.read_bytes() == b"external edit"
    assert not delivery._journal_path(root, job).exists()
    assert not list(final.parent.glob(".lightwork-*.tmp"))


def test_import_retry(tmp_path, monkeypatch):
    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Sample-106.CR3"
    source.touch()
    prior = tmp_path / "Sample-106-Edit.tif"
    prior.write_bytes(b"existing edit")
    prior_hash = hashlib.sha256(prior.read_bytes()).hexdigest()
    jobs = [_job(root, source, i) for i in range(3)]

    def publish(job):
        return delivery.publish(job, Path(job["master"]))

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(publish, jobs[:2]))
    names = {path.name for path in paths}
    after_hash = hashlib.sha256(prior.read_bytes()).hexdigest()
    assert names == {'Sample-106-Edit-2.tif','Sample-106-Edit-3.tif'} and prior_hash == after_hash
    assert [path.read_bytes() for path in paths] == [Path(job["master"]).read_bytes() for job in jobs[:2]]

    requests = [delivery.request_import(root, job, path) for job, path in zip(jobs, paths)]
    host = _host(root, jobs)
    host.stackTopByPhotoId[jobs[1]["photo_id"]] = jobs[2]["photo_id"]
    host.move = lambda source, target: None
    host.poll()
    assert all(delivery.read_receipt(root, request) is None for request in requests)
    host.move = lambda source, target: bool(Path(source).rename(target))
    host.poll()
    assert all(delivery.read_receipt(root, request)["ok"] for request in requests)
    assert [host.stacked[str(path)] for path in paths] == [10, 12]
    imports_per_file = [host.counts[str(path)] for path in paths]

    real_link = os.link

    def reject_destination(src, dest):
        if Path(dest).parent == source.parent:
            raise PermissionError(errno.EACCES, "Unwritable destination")
        return real_link(src, dest)

    monkeypatch.setattr(delivery.os, "link", reject_destination)
    with pytest.raises(delivery.PublicationUncertain, match="Unwritable destination"):
        publish(jobs[2])
    host.poll()
    receipts = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (root / "import_receipts").glob("*.json")
    ]
    failed_receipt = next((receipt for receipt in receipts if receipt["photo_id"] == jobs[2]["photo_id"]), None)
    assert imports_per_file == [1,1] and failed_receipt is None
    assert not (tmp_path / "Sample-106-Edit-4.tif").exists()
    assert len(receipts) == 2


def test_reconcile_link_without_published_journal(tmp_path, monkeypatch):
    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Falé (side).CR3"
    source.touch()
    job = _job(root, source, 0)
    master = Path(job["master"])
    real_write = delivery._write_journal

    def interrupt(journal, record):
        if record["phase"] == "published":
            raise OSError("Interrupted before the publication acknowledgment")
        real_write(journal, record)

    monkeypatch.setattr(delivery, "_write_journal", interrupt)
    with pytest.raises(delivery.PublicationUncertain):
        delivery.publish(job, master)
    path, = tmp_path.glob("*.tif")
    assert path.read_bytes() == master.read_bytes()
    monkeypatch.setattr(delivery, "_write_journal", real_write)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda _: delivery.publish(job, master), range(2))) == [path, path]
    assert list(tmp_path.glob("*.tif")) == [path]
    path.write_bytes(b"replaced")
    with pytest.raises(delivery.PublicationUncertain):
        delivery.publish(job, master)


def test_import_rejects_wrong_catalog_and_retries_same_tiff(tmp_path):
    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Falé (side).CR3"
    source.touch()
    job = _job(root, source, 0)
    path = delivery.publish(job, Path(job["master"]))
    request = delivery.request_import(root, job, path)
    host = _host(root, [job])
    host.catalogPath = str(tmp_path / "Other.lrcat")
    host.poll()
    receipt = delivery.read_receipt(root, request)
    assert not receipt["ok"]
    assert host.counts[str(path)] is None
    host.catalogPath = job["catalog_id"]
    retry = delivery.request_import(root, job, path)
    assert retry["request_id"] != request["request_id"]
    host.poll()
    assert delivery.read_receipt(root, retry)["ok"]
    assert host.counts[str(path)] == 1


def test_save_uses_confirmed_snapshot_and_rejects_old_failure(tmp_path):
    from StudioBackdrop.app.review import reduce, save_snapshot

    root = tmp_path / str(uuid4())
    root.mkdir()
    source = tmp_path / "source.CR3"
    jobs = [_job(root, source, i) for i in range(2)]
    state = reduce({}, {"type": "initialize", "jobs": jobs})
    for job in jobs:
        result = {**job, "alpha": "/alpha.png", "diagnostics": "/metrics.json", "warnings": [], "timings": {}}
        state = reduce(state, {"type": "complete", "result": result})
    first, second = jobs
    state = reduce(state, {**first, "type": "approve"})
    snapshot = save_snapshot(state)
    state = reduce(state, {**second, "type": "approve"})
    state = reduce(state, {"type": "save_reviewed", "snapshot": snapshot, "attempt_id": "a"})
    assert tuple(state["save_batch"]) == tuple(snapshot)
    failure = {**first, "type": "save_failed", "attempt_id": "a", "error": "unwritable"}
    state = reduce(state, failure)
    state = reduce(state, {"type": "save_reviewed", "snapshot": snapshot, "attempt_id": "b"})
    assert tuple(state["saving"]) == tuple(snapshot)
    assert reduce(state, failure) == state
    receipt = {**first, "ok": True, "attempt_id": "a", "final_path": "/old.tif"}
    assert reduce(state, {"type": "receipt", "receipt": receipt}) == state
    receipt.update(attempt_id="b", index=second["index"])
    assert reduce(state, {"type": "receipt", "receipt": receipt}) == state


def test_export_settings_save_snapshot_and_retry_import(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    from StudioBackdrop.tests.test_window import open_review
    from StudioBackdrop.app.views import CARD

    view = open_review(tmp_path, qtbot, monkeypatch)
    jobs = [row["job"] for row in view.state["photos"].values()]
    for job in jobs:
        Path(job["source"]).touch()
    root = Path(jobs[0]["input"]).parent.parent
    host = _host(root, jobs)
    host.catalogPath = str(tmp_path / "Wrong.lrcat")

    view.controller.submit({**jobs[0], "type": "approve"})
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    view.save_reviewed.trigger()
    dialog = view._export_options_dialog
    assert any("1 approved photo" in label.text() for label in dialog.findChildren(QLabel))
    assert dialog.settings() == {
        "codec": "tiff", "bits": 16, "compression": "none", "quality": 80, "color_space": "source",
    }
    view.controller.submit({**jobs[1], "type": "approve"})
    qtbot.waitUntil(lambda: len(view.state["approvals"]) == 2)
    qtbot.mouseClick(dialog.buttons.button(dialog.buttons.StandardButton.Ok), Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: bool(list((root / "import_requests").glob("*.request"))))
    card = lambda: view._items["A"].data(CARD)
    qtbot.waitUntil(lambda: card()["delivery"] == "Exporting")
    assert "Waiting for Lightroom import" in card()["message"]
    host.poll()
    qtbot.waitUntil(view.retry_delivery.isEnabled)
    assert card()["delivery"] == "Failed Delivery"
    assert "Retry Delivery" in view.statusBar().currentMessage()
    assert "Retry Photo" not in view.statusBar().currentMessage()
    assert not (tmp_path / "B-Edit.tif").exists()
    assert host.counts[str(tmp_path / "A-Edit.tif")] is None

    host.catalogPath = jobs[0]["catalog_id"]
    view.retry_delivery.trigger()
    qtbot.waitUntil(lambda: len(list((root / "import_requests").glob("*.request"))) == 2)
    host.poll()
    qtbot.waitUntil(lambda: len(view.state["receipts"]) == 1)
    assert not view.statusBar().currentMessage()
    assert card()["delivery"] == "Exported"
    assert Path(jobs[0]["input"]).exists()
    assert Path(jobs[1]["input"]).exists()
    assert Path(view.state["photos"]["B"]["result"]["master"]).exists()
    assert view.controller._revisions.latest_revision("A") == jobs[0]["revision"]
    assert view.controller._revisions.latest_revision("B") == jobs[1]["revision"]
    assert host.counts[str(tmp_path / "A-Edit.tif")] == 1
    assert sorted(path.name for path in tmp_path.glob("*-Edit*.tif")) == ["A-Edit.tif"]
    assert view.save_reviewed.isEnabled()


def test_export_settings_recheck_pending_work(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    job = view.state["photos"]["A"]["job"]
    view.controller.submit({**job, "type": "approve"})
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    view.save_reviewed.trigger()
    dialog = view._export_options_dialog
    monkeypatch.setattr(view.pending_strokes, "has_photo", lambda *args: True)
    dialog.buttons.button(dialog.buttons.StandardButton.Ok).click()
    events = []
    view.controller.activity.connect(events.append)
    view.controller.submit({"type": "pause"})
    qtbot.waitUntil(lambda: any(event["type"] == "pause" for event in events))
    assert not view.state["saving"]


def test_cancel_export_settings_keeps_approval_and_session_defaults(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt

    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    job = view.state["photos"]["A"]["job"]
    view.controller.submit({**job, "type": "approve"})
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    commands = []
    monkeypatch.setattr(view.controller, "submit", commands.append)

    view.save_reviewed.trigger()
    assert not view.save_reviewed.isEnabled()
    dialog = view._export_options_dialog
    dialog.codec.setCurrentIndex(dialog.codec.findData("jpeg"))
    qtbot.mouseClick(dialog.buttons.button(dialog.buttons.StandardButton.Cancel), Qt.MouseButton.LeftButton)
    assert view.save_reviewed.isEnabled()
    assert not commands
    assert {key[1] for key in view.state["approvals"]} == {"A"}
    view.save_reviewed.trigger()
    assert view._export_options_dialog.codec.currentData() == "tiff"
    view._export_options_dialog.reject()


def test_encoding_rejects_replaced_approved_master(tmp_path):
    from studio_backdrop.color import srgb

    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Original.CR3"
    source.touch()
    job = _job(root, source, 0)
    master = Path(job["master"])
    job["approved_master_sha256"] = delivery._digest(master)
    job["export_settings"] = {"codec": "tiff", "bits": 16}
    replacement = master.with_name("replacement.tif")
    tifffile.imwrite(replacement, np.full((3, 4, 3), 15000, dtype=np.uint16),
                     photometric="rgb", iccprofile=srgb())
    replacement.replace(master)
    with pytest.raises(ValueError, match="approved master"):
        delivery.publish(job, master)
    assert not list((root / "delivery").glob("*.json"))
    assert not (tmp_path / "Original-Edit.tif").exists()


def test_stopped_original_exports_its_pinned_rendition_and_keeps_it_until_receipt(tmp_path):
    from studio_backdrop.color import srgb
    from studio_backdrop import image_io

    from StudioBackdrop.app import protocol, recovery, review
    from StudioBackdrop.app.preferences import WorkspaceSettings
    from StudioBackdrop.tests.test_scheduler import publish, session

    root, (job, *_) = session(tmp_path)
    source = Path(job["source"])
    source.write_bytes(b"Lightroom source photo")
    existing_edit = source.with_name(f"{source.stem}-Edit.tif")
    existing_edit.write_bytes(b"Existing exported photo")
    transfer = Path(job["input"])
    pixels = np.arange(60, dtype=np.uint16).reshape((4, 5, 3)) * 1024
    profile = srgb()
    camera = "Lightroom test camera"
    tifffile.imwrite(
        transfer, pixels, photometric="rgb", iccprofile=profile,
        extratags=[(274, "H", 1, 6, False), (272, "s", 0, camera, False)],
    )
    incoming = root / "incoming" / "0.json"
    publish(incoming, job)
    verified = protocol.read_job(protocol.prepare_job(incoming, expected=job))

    state = review.reduce({}, {"type": "initialize", "jobs": [verified]})
    state = review.reduce(state, {"type": "stop_initial", "targets": {job["photo_id"]: 1}})
    stopped = state["photos"][job["photo_id"]]["job"]
    assert stopped["original_only"]
    result = {**stopped, "master": stopped["input"], "approved_master_sha256": stopped["sha256"],
              "warnings": [], "timings": {}, "deferred_subject": True}
    state = review.reduce(state, {"type": "complete", "result": result})
    state = review.reduce(state, {**stopped, "type": "approve"})
    snapshot = review.save_snapshot(state)
    assert len(snapshot) == 1
    state = review.reduce(state, {
        "type": "save_reviewed", "snapshot": snapshot, "attempt_id": "export-original",
        "export_settings": {"codec": "tiff", "bits": 16, "color_space": "source"},
    })
    approved, = state["saving"].values()
    final = delivery.publish(approved, transfer)
    assert final.name == f"{source.stem}-Edit-2.tif"
    assert delivery._digest(transfer) == verified["sha256"]
    assert existing_edit.read_bytes() == b"Existing exported photo"
    with tifffile.TiffFile(final) as tif:
        page = tif.pages[0]
        np.testing.assert_array_equal(page.asarray(), image_io.orient(pixels, 6))
        assert page.tags[34675].value == profile
        assert page.tags[272].value == camera
        assert page.tags.get(274) is None or page.tags[274].value == 1

    options = WorkspaceSettings(cleanup_after_import=True)
    assert recovery.recover(root, job["catalog_id"], settings=options)[0]["status"] == "pending_import"
    assert transfer.is_file()
    request = delivery.request_import(root, approved, final)
    host = _host(root, [verified])
    host.poll()
    receipt = delivery.read_receipt(root, request)
    assert receipt["ok"]
    assert delivery.confirmed_import(root, approved, receipt)
    assert recovery.recover(root, job["catalog_id"], settings=options)[0]["status"] == "saved"
    assert not transfer.exists()
    assert final.is_file() and source.read_bytes() == b"Lightroom source photo"
