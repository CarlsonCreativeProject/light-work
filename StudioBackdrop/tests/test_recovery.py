import errno
import hashlib
import os
from pathlib import Path

import pytest

from StudioBackdrop.app import delivery, protocol, recovery
from StudioBackdrop.tests.test_delivery import _host
from StudioBackdrop.tests.test_scheduler import publish, session


def test_restart(tmp_path, qtbot):
    from uuid import uuid4

    from StudioBackdrop.app.window import open_session

    root, jobs = session(tmp_path)
    originals = [Path(job["source"]) for job in jobs]
    for path in originals:
        path.write_bytes(path.name.encode())
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in originals]

    verified = []
    for job in jobs:
        Path(job["input"]).write_bytes(job["photo_id"].encode())
        incoming = root / "incoming" / f"{job['index']}.json"
        publish(incoming, job)
        verified.append(protocol.read_job(protocol.prepare_job(incoming, expected=job)))

    first, second, _ = verified
    outputs = []
    for job in (first, second):
        master = root / f"master-{job['index']}.tif"
        master.write_bytes(("TIFF " + job["photo_id"]).encode())
        outputs.append(delivery.publish(job, master))
    host = _host(root, verified)
    delivery.request_import(root, first, outputs[0])
    host.poll()
    assert host.counts[str(outputs[0])] == 1
    # A dead listener may leave a command with no receipt.
    old_request = delivery.request_import(root, second, outputs[1])

    host.catalogPath = str(tmp_path / "Wrong.lrcat")
    wrong = recovery.recover(root, host.catalogPath)
    host.poll()
    wrong_catalog_imports = sum(1 for row in wrong if row["status"] == "pending_import")
    assert host.counts[str(outputs[1])] is None

    host.catalogPath = first["catalog_id"]
    rows = recovery.recover(root, host.catalogPath)
    pending_imports = [row["job"]["photo_id"] for row in rows if row["status"] == "pending_import"]
    recoverable = [row["job"]["photo_id"] for row in rows if row["status"] == "ready"]
    source_hashes_unchanged = before == [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in originals
    ]
    assert wrong_catalog_imports == 0 and pending_imports == ['B']
    assert recoverable == ['C'] and source_hashes_unchanged

    token = str(uuid4())
    host.importToken = token
    host.poll()
    assert host.counts[str(outputs[1])] is None
    view = open_session(root, recovered=rows, token=token)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: len(list((root / "import_requests").glob("*.request"))) == 3)
    host.poll()
    qtbot.waitUntil(lambda: len(view.state.get("receipts", {})) == 2)
    assert not delivery.read_receipt(root, old_request)["ok"]
    view.close()
    assert [host.counts[str(path)] for path in outputs] == [1, 1]
    assert [row["status"] for row in recovery.recover(root, host.catalogPath)] == [
        "saved", "saved", "ready",
    ]

    Path(jobs[2]["input"]).write_bytes(b"changed")
    assert recovery.recover(root, host.catalogPath)[2]["status"] == "blocked"
    assert recovery.recover(root, host.catalogPath)[2]["status"] == "blocked"


def test_resume_menu_starts_catalog_bound_listener(tmp_path):
    import shlex

    from lupa.lua51 import LuaRuntime

    root, jobs = session(tmp_path)
    catalog = jobs[0]["catalog_id"]
    # Real Lightroom local identifiers are decimal strings.
    binding = ["1", catalog, *(value for i, job in enumerate(jobs, 10) for value in (str(i), job["source"]))]
    (root / "host-session").write_bytes(("\0".join(binding) + "\0").encode())
    launcher = tmp_path / "Lightwork"
    launcher.touch()
    runtime = LuaRuntime(unpack_returned_tuples=True)
    lua = runtime.globals()
    lua.plugin = str(Path(__file__).resolve().parents[1] / "Lightwork.lrplugin")
    lua.root = str(root)
    lua.temp = str(tmp_path)
    lua.catalogPath = str(tmp_path / "Wrong.lrcat")
    lua.launcher = str(launcher)
    lua.firstSource = jobs[0]["source"]
    token = "12345678-1234-4123-a123-123456789abc"
    lua.token = token
    lua.child = lambda parent, leaf: str(Path(parent) / leaf)
    lua.leaf = lambda path: Path(path).name
    lua.exists = lambda path: "file" if Path(path).is_file() else None
    runtime.execute("""
        package.path = plugin .. "/?.lua;" .. package.path
        _PLUGIN = {path = plugin}
        local photo = {localIdentifier = 10, getRawMetadata = function() return firstSource end}
        local catalog = {
            getPath = function() return catalogPath end,
            getAllPhotos = function() return {photo} end,
        }
        tasks = {}
        local modules = {
            LrApplication = {activeCatalog = function() return catalog end},
            LrDialogs = {
                message = function(title, detail)
                    assert(title == "Light Work")
                    message = detail
                end,
                confirm = function(title)
                    assert(title == "Recover Light Work Session")
                    return "ok"
                end,
            },
            LrFileUtils = {
                directoryEntries = function() return string.gmatch(root, ".+") end,
                exists = exists,
            },
            LrPathUtils = {
                child = child, leafName = leaf, getStandardFilePath = function() return temp end,
            },
            LrTasks = {
                startAsyncTask = function(task) tasks[#tasks + 1] = task end,
                pcall = pcall,
                execute = function(command) launchCommand = command; return 0 end,
                sleep = function() coroutine.yield() end,
            },
            LrPrefs = {prefsForPlugin = function() return {launcherPath = launcher} end},
            LrUUID = {generateUUID = function() return token end},
            LrExportSession = {},
        }
        function import(name) return assert(modules[name], name) end
        assert(require("Render").errorText("Épreuve " .. string.char(255)) == "Épreuve ?")
        local info = dofile(child(plugin, "Info.lua"))
        assert(info.LrToolkitIdentifier == "com.carlsoncreative.lightwork")
        assert(info.LrPluginName == "Light Work")
        local items = info.LrLibraryMenuItems
        assert(items[1].title == "Open in Light Work" and items[1].file == "Start.lua")
        assert(items[2].title == "Recover Light Work Session" and items[2].file == "Resume.lua")
        function openMenu()
            dofile(child(plugin, items[2].file))
            tasks[#tasks]()
        end
        local importer = require("Import")
        function importer.run(path, id, jobs, photos, running, launchToken)
            assert(path == root and id == leaf(root) and running())
            assert(jobs[1].catalog_id == catalogPath and jobs[1].photo_id == "10")
            assert(photos[1] == photo and photos[2] == nil and launchToken == token)
            listenerStarted = true
        end
        openMenu()
        assert(#tasks == 1 and message:find("No interrupted"))
    """)
    lua.catalogPath = catalog
    runtime.execute("""
        openMenu()
        assert(#tasks == 4)
        listener = coroutine.create(tasks[4])
        assert(coroutine.resume(listener))
        assert(not listenerStarted)
    """)
    (root / f"host-{token}.ready").touch()
    runtime.execute("""
        assert(coroutine.resume(listener))
        assert(listenerStarted)
        tasks[3]()
    """)
    assert shlex.split(lua.launchCommand) == [
        str(launcher), "--session", str(root), "--catalog", catalog, "--token", token,
    ]


def test_close_confirms_discard_and_keeps_pending_delivery(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox

    from StudioBackdrop.tests.test_window import open_review

    managed = open_review(tmp_path, qtbot, monkeypatch)
    managed._managed = True
    rows = managed.state["photos"]
    first = rows["A"]["result"]
    original = Path(first["source"])
    original.write_bytes(b"original RAW")
    final = delivery.publish(first, Path(first["master"]))
    pinned = Path(first["input"])
    disposable = Path(rows["B"]["job"]["input"])
    master = Path(rows["B"]["result"]["master"])
    unrelated = managed._root / "keep.txt"
    unrelated.write_bytes(b"unrelated")
    managed.close()
    dialog = managed.findChild(QMessageBox)
    assert "Recover Light Work Session" in dialog.informativeText()
    qtbot.mouseClick(dialog.button(QMessageBox.StandardButton.Cancel), Qt.MouseButton.LeftButton)
    assert managed.isVisible() and disposable.exists()
    managed.close()
    qtbot.waitUntil(lambda: any(d.isVisible() for d in managed.findChildren(QMessageBox)))
    dialog = next(d for d in managed.findChildren(QMessageBox) if d.isVisible())
    qtbot.mouseClick(dialog.button(QMessageBox.StandardButton.Discard), Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not managed.isVisible())
    assert pinned.exists() and final.is_file() and Path(first["master"]).is_file()
    assert not disposable.exists() and not master.exists()
    assert original.read_bytes() == b"original RAW" and unrelated.read_bytes() == b"unrelated"
    assert [item["status"] for item in recovery.recover(managed._root, first["catalog_id"])] == [
        "pending_import",
    ]


@pytest.mark.skipif(os.name != "posix", reason="Exercises the macOS temporary-directory alias")
def test_import_from_canonical_temp_directory(tmp_path):
    from uuid import uuid4

    alias = tmp_path / "alias"
    directory = tmp_path / "real"
    directory.mkdir()
    alias.symlink_to(directory, target_is_directory=True)
    root = directory / str(uuid4())
    root.mkdir()
    source = tmp_path / "A.CR3"
    source.write_bytes(b"original")
    job = {
        "session_id": root.name, "catalog_id": str(tmp_path / "Studio.lrcat"),
        "photo_id": "1", "copy_id": "original", "index": 0, "source": str(source),
        "input": str(alias / root.name / "input" / "0.tif"),
        "revision": 1, "sha256": "0" * 64,
    }
    master = root / "master.tif"
    master.write_bytes(b"master")
    final = delivery.publish(job, master)
    request = delivery.request_import(root, job, final)
    assert request["final_path"] == str(final)


def _pending_delivery(tmp_path):
    from uuid import uuid4

    root, jobs = session(tmp_path)
    first = jobs[0]
    Path(first["source"]).write_bytes(b"original")
    pinned = Path(first["input"])
    pinned.write_bytes(b"pinned")
    incoming = root / "incoming" / "0.json"
    publish(incoming, first)
    job = protocol.read_job(protocol.prepare_job(incoming, expected=first))
    master = root / "attempts" / str(uuid4()) / "result" / "master.tif"
    master.parent.mkdir(parents=True)
    master.write_bytes(b"verified master")
    final = delivery.publish(job, master)
    journal = root / "delivery" / "0-1.json"
    return root, job, pinned, master, final, journal


def test_recover_exported_checkpoint_and_newer_approved_revision(tmp_path):
    from StudioBackdrop.app import review
    from StudioBackdrop.app.history import RevisionStore

    root, job, pinned, master, final, _ = _pending_delivery(tmp_path)
    request = delivery.request_import(root, job, final)
    _host(root, [job]).poll()
    receipt = delivery.read_receipt(root, request)
    photo = job["photo_id"]
    revisions = RevisionStore(root)
    result = {**job, "master": str(master), "alpha": str(master), "diagnostics": str(master),
              "warnings": [], "timings": {}}
    revisions.record(photo, 1, "analysis", {"job": job, "result": result})

    def reopen():
        rows = recovery.recover(root, job["catalog_id"])
        return review.reduce({}, {"type": "initialize", "jobs": [row["job"] for row in rows],
                                  "recovered": rows})

    state = reopen()
    key = (job["session_id"], photo, 1)
    assert state["receipts"][key] == receipt
    assert state["photos"][photo]["result"] == result and pinned.exists()
    revisions.record(photo, 2, "manual", {
        "job": {**job, "revision": 2}, "result": {**result, "revision": 2},
    })
    revisions.set_approval(photo, 2, "manual")
    state = reopen()
    assert state["receipts"] == {key: receipt}
    assert list(review.save_snapshot(state)) == [(job["session_id"], photo, 2)]
    assert state["photos"][photo]["revision_history"]["past"]
    revised_key = (job["session_id"], photo, 2)
    state = review.reduce(state, {"type": "save_reviewed", "overwrite_receipts": {revised_key: receipt}})
    approved = state["saving"][revised_key]
    master.write_bytes(b"Edited again")
    assert delivery.publish(approved, master) == final
    state = reopen()
    assert state["saving"][revised_key]["overwrite_receipt"] == receipt
    assert state["receipts"] == {key: receipt}
    assert state["photos"][photo]["job"]["revision"] == 2
    assert state["photos"][photo]["result"]["master"] == str(master)
    request = delivery.request_import(root, approved, final)
    _host(root, [job]).poll()
    state = reopen()
    assert state["receipts"][revised_key] == delivery.read_receipt(root, request)
    assert state["photos"][photo]["status"] == "Reviewed"
    recovery.discard_unsaved(root)
    assert not pinned.exists() and final.is_file()


def test_confirmed_import_retries_offline_scratch_cleanup(tmp_path):
    from StudioBackdrop.app.history import RevisionStore
    from StudioBackdrop.app.preferences import WorkspaceSettings
    from StudioBackdrop.app.scratch import ScratchStore

    root, job, pinned, _, final, _ = _pending_delivery(tmp_path)
    volume = tmp_path / "scratch"
    volume.mkdir()
    scratch = ScratchStore(root, [volume])
    artifacts = scratch.reserve(root.name, job["photo_id"], 1)
    unrelated = scratch.reserve(root.name, "B", 1)
    (unrelated / "keep").touch()
    revisions = RevisionStore(root, scratch=scratch)
    revisions.record(job["photo_id"], job["revision"], "analysis", {"job": job})
    request = delivery.request_import(root, job, final)
    host = _host(root, [job])
    host.poll()
    assert delivery.read_receipt(root, request)["ok"]
    offline = volume.rename(tmp_path / "offline")
    settings = WorkspaceSettings(cleanup_after_import=False)
    rows = recovery.recover(root, job["catalog_id"], settings=settings)
    assert rows[0]["status"] == "saved"
    assert revisions.has_current(job["photo_id"])
    assert pinned.exists()

    offline.rename(volume)
    retry = delivery.request_import(root, job, final)
    host.poll()
    assert delivery.read_receipt(root, retry)["ok"] and host.counts[str(final)] == 1
    recovery.recover(root, job["catalog_id"], settings=settings)
    assert not artifacts.exists() and not revisions.has_current(job["photo_id"])
    assert (unrelated / "keep").exists()
    assert pinned.exists() and final.is_file() and Path(job["source"]).is_file()


def test_discard_finishes_after_scratch_reconnects(tmp_path):
    from StudioBackdrop.app.scratch import ScratchStore

    root, jobs = session(tmp_path)
    volume = tmp_path / "scratch"
    volume.mkdir()
    scratch = ScratchStore(root, [volume])
    directory = scratch.reserve(root.name, jobs[0]["photo_id"], 1)
    (directory / "discard").touch()
    offline = volume.rename(tmp_path / "offline")

    recovery.discard_unsaved(root)
    assert not (root / "closed").exists()
    assert (root / "discarded-0").is_file()

    offline.rename(volume)
    assert recovery.recover(root, jobs[0]["catalog_id"]) == []
    assert not directory.exists() and (root / "closed").is_file()


def test_keep_for_later_restores_matching_approval(tmp_path, qtbot, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from StudioBackdrop.app import review
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    job = view.state["photos"]["A"]["job"]
    view.controller.submit({**job, "type": "approve"})
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    view._managed = True
    view.close()
    dialog = view.findChild(QMessageBox)
    assert "Catalog.lrcat" in dialog.text()
    assert "3 photos still to save to Lightroom" in dialog.text()
    next(button for button in dialog.buttons() if button.text() == "Keep for Later").click()
    assert not view.isVisible() and not (view._root / "closed").exists()
    assert recovery.recover(view._root, str(tmp_path / "Other Catalog.lrcat")) == []
    rows = recovery.recover(view._root, job["catalog_id"])
    state = review.reduce({}, {
        "type": "initialize", "jobs": [row["job"] for row in rows], "recovered": rows,
    })
    assert list(review.save_snapshot(state)) == [(job["session_id"], "A", job["revision"])]


def test_keep_for_later_protects_a_draft_on_another_photo(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox

    from StudioBackdrop.app.strokes import Stroke
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("smooth")
    key = view._draft_key()
    stroke = Stroke(((20, 20),), 8, 100, 25, 0)
    assert view.pending_strokes.add(key, stroke)
    view._set_active("A")
    view._managed = True
    try:
        view.close()
        dialog = view._close_dialog
        keep = view._close_keep_button
        cancel = dialog.button(QMessageBox.StandardButton.Cancel)
        assert view.isVisible() and not keep.isEnabled()
        assert dialog.defaultButton() is cancel
        assert "B.raw (Smooth Background)" in dialog.informativeText()
        assert dialog.button(QMessageBox.StandardButton.Discard).text() == "Discard Unsaved Work"
        assert view.pending_strokes.get(key) == (stroke,)
        cancel.click()

        qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
        assert view.active_id == "B"
        qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
        assert not view.pending_strokes.get(key)
        view.close()
        assert view._close_keep_button.isEnabled()
        view._close_keep_button.click()
        assert not view.isVisible()
    finally:
        if view._close_dialog is not None:
            view._close_dialog.button(QMessageBox.StandardButton.Cancel).click()
        view._managed = False


def test_keep_for_later_waits_for_an_open_polygon(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtWidgets import QMessageBox

    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("polygonal_lasso")
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    point = canvas.source_transform.map(QPointF(20, 20)).toPoint()
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    assert canvas.selection_active
    view._managed = True
    try:
        view.close()
        dialog = view._close_dialog
        assert not view._close_keep_button.isEnabled()
        assert "B.raw (Polygonal Lasso)" in dialog.informativeText()
        dialog.button(QMessageBox.StandardButton.Cancel).click()
        assert canvas.selection_active
        qtbot.keyClick(canvas, Qt.Key.Key_Escape)
        assert not canvas.selection_active
        view.close()
        assert view._close_keep_button.isEnabled()
        view._close_keep_button.click()
        assert not view.isVisible()
    finally:
        if view._close_dialog is not None:
            view._close_dialog.button(QMessageBox.StandardButton.Cancel).click()
        view._managed = False


@pytest.mark.parametrize("failure", ["missing", "read_error"])
def test_recovery_retains_pending_delivery_when_destination_disconnects(tmp_path, monkeypatch, failure):
    import errno

    root, job, pinned, master, final, journal = _pending_delivery(tmp_path)
    digest = delivery._digest

    def unavailable(path):
        if path == final:
            raise OSError(errno.EIO, "Destination offline")
        return digest(path)

    offline = final.with_suffix(".offline")
    if failure == "missing":
        final.rename(offline)
    else:
        monkeypatch.setattr(delivery, "_digest", unavailable)
    unavailable_row = recovery.recover(root, job["catalog_id"])[0]
    assert unavailable_row["status"] == "blocked"
    assert journal.is_file() and not list((root / "quarantine").glob("delivery-*"))
    recovery.discard_unsaved(root)
    assert pinned.exists() and master.exists() and journal.is_file()
    assert not (root / "closed").exists()

    if failure == "missing":
        offline.rename(final)
    else:
        monkeypatch.setattr(delivery, "_digest", digest)
    recovered, = recovery.recover(root, job["catalog_id"])
    assert recovered["status"] == "pending_import"
    assert recovered["final"] == final
    request = delivery.request_import(root, recovered["job"], recovered["final"])
    host = _host(root, [job])
    host.poll()
    assert delivery.read_receipt(root, request)["ok"] and host.counts[str(final)] == 1


def test_recovery_quarantines_invalid_delivery_journal(tmp_path):
    root, job, pinned, master, _, journal = _pending_delivery(tmp_path)
    journal.write_text("{incomplete", encoding="utf-8")
    assert recovery.recover(root, job["catalog_id"])[0]["status"] == "blocked"
    assert not journal.exists() and len(list((root / "quarantine").glob("delivery-*"))) == 1
    recovery.discard_unsaved(root)
    assert pinned.exists() and master.exists() and not (root / "closed").exists()


@pytest.mark.parametrize("stage_kind", ["matching", "unrelated", "symlink"])
@pytest.mark.parametrize("prefix", [".lightwork-", ".studio-backdrop-"])
def test_recovery_cleans_only_a_published_staging_hard_link(tmp_path, monkeypatch, stage_kind, prefix):
    import json

    with monkeypatch.context() as fixture:
        fixture.setattr(delivery, "_STAGE_PREFIX", prefix)
        root, job, _, _, final, journal = _pending_delivery(tmp_path)
    stage = Path(json.loads(journal.read_text())["stage"])
    if stage_kind == "matching":
        os.link(final, stage)
    elif stage_kind == "unrelated":
        stage.write_bytes(final.read_bytes())
    else:
        try:
            stage.symlink_to(final)
        except OSError as exc:
            pytest.skip(f"Host cannot create symlinks: {exc}")

    recovered = recovery.recover(root, job["catalog_id"])[0]
    assert recovered["status"] == "pending_import"
    assert final.read_bytes() == b"verified master"
    assert stage.exists(follow_symlinks=False) is (stage_kind != "matching")


@pytest.mark.parametrize("error_code", [errno.EACCES, errno.ENOSPC])
def test_close_keeps_approved_revision_after_destination_denies_publication(
    tmp_path, qtbot, monkeypatch, error_code,
):
    import numpy as np
    import tifffile
    from PySide6.QtWidgets import QMessageBox
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    result = view.state["photos"]["B"]["result"]
    Path(result["source"]).write_bytes(b"raw")
    real_link = delivery.os.link

    def deny_stage(src, dest):
        if Path(src).name.startswith(".lightwork-"):
            raise OSError(error_code, "Destination write failed")
        return real_link(src, dest)

    monkeypatch.setattr(delivery.os, "link", deny_stage)
    view._submit("approve", "B")
    qtbot.waitUntil(lambda: bool(view.state["approvals"]))
    view.controller.submit({
        "type": "save_reviewed", "attempt_id": "interrupted",
        "export_settings": {"codec": "tiff", "bits": 16},
    })
    qtbot.waitUntil(lambda: bool(view.state["save_errors"])
        or any(work.error or work.finished for work in view._deliveries.values()))
    key = (result["session_id"], "B", 1)
    assert key in view.state["saving"]
    assert "Save needs recovery" in view._deliveries[key].error
    view._submit("mark_needs_review", "B")
    view._submit("edit", "B", surface_settings={"wall_smoothing": .25})
    activity = []
    view.controller.activity.connect(activity.append)
    view.controller.submit({"type": "pause"})
    qtbot.waitUntil(lambda: any(event["type"] == "pause" for event in activity))
    assert key in view.state["saving"] and view.state["photos"]["B"]["job"]["revision"] == 1
    view._managed = True
    view.close()
    dialog = next(item for item in view.findChildren(QMessageBox) if item.isVisible())
    dialog.button(QMessageBox.StandardButton.Discard).click()
    assert not view.isVisible()
    assert not (tmp_path / "B-Edit.tif").exists()
    recovered, = recovery.recover(view._root, result["catalog_id"])
    assert recovered["status"] == "pending_import" and recovered["job"]["revision"] == 1
    monkeypatch.setattr(delivery.os, "link", real_link)
    final = delivery.publish(recovered["job"], Path(recovered["job"]["master"]))
    assert recovered["job"]["approved_master_sha256"] == result["approved_master_sha256"]
    np.testing.assert_array_equal(tifffile.imread(final), tifffile.imread(result["master"]))


def test_failed_approval_revocation_stays_reviewed_after_reopen(tmp_path, qtbot, monkeypatch):
    from errno import ENOSPC
    from StudioBackdrop.app.history import RevisionStore
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    view.approve_selected.trigger()
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    job = view.state["photos"]["B"]["job"]
    original_write = RevisionStore._write

    def disk_full(store, photo, index):
        if photo == "B" and index.get("approval") is None:
            raise OSError(ENOSPC, "Disk full")
        original_write(store, photo, index)

    monkeypatch.setattr(RevisionStore, "_write", disk_full)
    view.mark_review.trigger()
    qtbot.waitUntil(lambda: "Disk full" in view.statusBar().currentMessage())
    assert view.state["photos"]["B"]["status"] == "Reviewed"
    assert view.save_reviewed.isEnabled()
    reopened = recovery.recover(view._root, job["catalog_id"])
    assert next(row for row in reopened if row["job"]["photo_id"] == "B")["approval_method"] == "manual"
