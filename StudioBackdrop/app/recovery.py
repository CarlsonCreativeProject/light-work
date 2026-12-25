"""Reconcile an interrupted session without writing to the Lightroom catalog."""

import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from fnmatch import fnmatchcase
from pathlib import Path
from uuid import UUID, uuid4

from . import delivery, protocol, review
from .history import RevisionStore
from .preferences import Preferences
from .scheduler import initial_render_job, load_manifest
from .scratch import ScratchStore

_JOURNAL = re.compile(r"(\d+)-([1-9]\d*)\.json")
_REQUEST = re.compile(r"([0-9a-f]{32})\.request")
_RECORD_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError)


def _io_failure(error):
    # The rendition protocol exposes validation failures as ValueError, including
    # inaccessible files. Its exception chain still carries the original I/O error.
    while error is not None:
        if isinstance(error, OSError):
            return True
        error = error.__cause__
    return False


@contextmanager
def session_lock(root: Path):
    """Prevent two desktop processes from mutating one session."""
    path = root / "desktop.sqlite"
    if path.is_symlink():
        raise ValueError("Expected a private desktop lock")
    connection = sqlite3.connect(path, timeout=0)
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield
    finally:
        connection.close()


def _quarantine(root, path):
    if path.parent.is_symlink() or not path.exists(follow_symlinks=False):
        return
    directory = delivery._private_directory(root, "quarantine")
    name = f"{path.parent.name}-{path.name}-{uuid4().hex}"
    path.replace(directory / name)


def _records(root, name, suffix):
    directory = root / name
    if directory.is_symlink():
        raise ValueError(f"Expected a private {name} directory")
    try:
        return sorted(path for path in directory.iterdir() if fnmatchcase(path.name, suffix))
    except FileNotFoundError:
        return []


def _receipts(root, catalog):
    receipts = {}
    for path in _records(root, "import_requests", "*.request"):
        match = _REQUEST.fullmatch(path.name)
        if not match:
            _quarantine(root, path)
            continue
        receipt_path = root / "import_receipts" / f"{match[1]}.json"
        try:
            if path.is_symlink() or path.stat().st_size > 131072:
                raise ValueError("Invalid import request")
            version, request_id, session_id, catalog_id, photo_id, index, revision, final = (
                path.read_bytes().decode("utf-8").split("\0")
            )
            if (version, request_id, session_id, catalog_id) != (
                "1", match[1], root.name, catalog
            ):
                raise ValueError("Import request identity does not match the session")
            request = {
                "request_id": request_id, "session_id": session_id,
                "catalog_id": catalog_id, "photo_id": photo_id,
                "index": int(index), "revision": int(revision), "final_path": final,
            }
            if request["index"] < 0 or request["revision"] < 1:
                raise ValueError("Invalid import request revision or selection index")
        except _RECORD_ERRORS as exc:
            if not _io_failure(exc):
                _quarantine(root, path)
                _quarantine(root, receipt_path)
            continue
        try:
            receipt = delivery.read_receipt(root, request)
        except _RECORD_ERRORS as exc:
            if not _io_failure(exc):
                _quarantine(root, receipt_path)
            continue
        if receipt and receipt["ok"]:
            receipts[(photo_id, int(index), int(revision), final)] = receipt
    return receipts


def _pinned(root, base, *, allow_waiting=False):
    name = f"{base['index']}.json"
    ready = root / "jobs" / name
    incoming = root / "incoming" / name
    quarantine = root / "quarantine"
    if quarantine.is_symlink():
        raise ValueError("Expected a private quarantine directory")
    if any(quarantine.glob(f"jobs-{name}-*")) or any(quarantine.glob(f"incoming-{name}-*")):
        raise ValueError("The Lightroom rendition record was quarantined")
    current = ready
    try:
        if not ready.exists(follow_symlinks=False):
            current = incoming
            if not incoming.exists(follow_symlinks=False):
                if allow_waiting:
                    return base
                raise ValueError("Lightroom did not finish this rendition")
            protocol.prepare_job(incoming, expected=base)
            current = ready
        job = protocol.read_job(ready)
        if {key: value for key, value in job.items() if key != "sha256"} != base:
            raise ValueError("Rendition record does not match the session manifest")
    except _RECORD_ERRORS as exc:
        if not _io_failure(exc):
            _quarantine(root, current)
        raise
    return job


def _read_delivery_journal(base, path, revision):
    if path.is_symlink():
        raise ValueError("Expected a private delivery journal")
    job = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(job, dict):
        raise ValueError("Invalid delivery journal")
    expected = {key: value for key, value in base.items() if key != "version"}
    expected["revision"] = revision
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError("Delivery journal does not match the selection")
    identity = delivery._identity(job)
    record, final, stage = delivery._load_journal(path, identity, Path(base["source"]))
    master = Path(record["master"])
    if not master.is_absolute() or master.is_symlink():
        raise ValueError("Invalid saved master path")
    return identity, record, final, stage, master


def _delivery_row(root, base, path, revision, receipts):
    try:
        identity, record, final, stage, master = _read_delivery_journal(base, path, revision)
    except _RECORD_ERRORS as exc:
        if not _io_failure(exc):
            _quarantine(root, path)
        raise
    committed = record["phase"] == "published"
    delivery.verify_journal_file(record, final, stage)
    if committed:
        delivery._release_stage(stage, final)
    receipt = receipts.get((base["photo_id"], base["index"], revision, str(final)))
    approval_method = record.get("approval_method", "manual")
    if committed and receipt:
        return {"job": {**base, **identity}, "status": "saved", "receipt": receipt,
                "approval_method": approval_method}
    pinned = _pinned(root, base)
    if pinned["sha256"] != identity["sha256"]:
        raise ValueError("Delivery approval does not match the pinned Lightroom rendition")
    overwrite = {"overwrite_receipt": record["overwrite_receipt"]} if record.get("method") == "replace" else {}
    return {
        "job": {**base, **identity, **overwrite, "master": str(master),
                "export_settings": record.get("export_settings"),
                "approved_master_sha256": record.get("approved_master_sha256"),
                "approval_method": approval_method}, "status": "pending_import",
        "approval_method": approval_method,
        "final": final if committed else None,
    }


def _restore_checkpoint(row, pinned, checkpoint, revisions):
    job = checkpoint["job"]
    if (
        type(job.get("revision")) is not int or job["revision"] < 1
        or any(job.get(key) != value for key, value in pinned.items() if key != "revision")
        or "result" not in checkpoint
        or any(checkpoint["result"].get(key) != value for key, value in job.items()
               if key in pinned)
        or (checkpoint["result"].get("deferred_subject") and (
            not review.is_plain_original(job)
            or checkpoint["result"] != review.deferred_original_result(job)
        ))
    ):
        raise ValueError("The revision does not match the pinned Lightroom rendition")
    row.update(job=job, checkpoint=checkpoint,
               revision_history=revisions.availability(job["photo_id"], checkpoints=True),
               can_reset=revisions.can_reset(job["photo_id"]),
               approval_method=revisions.approval_method(job["photo_id"]))


def _prior_receipts(base, journals, receipts, current):
    # A subsequent overwrite can legitimately change the bytes at an older
    # destination. Check the journal and acknowledgment, not the current file.
    for revision, path in journals:
        if revision >= current["revision"]:
            continue
        try:
            identity, record, final, _, _ = _read_delivery_journal(base, path, revision)
        except _RECORD_ERRORS:
            continue
        key = (base["photo_id"], base["index"], revision, str(final))
        if (record["phase"] == "published" and key in receipts
                and identity["sha256"] == current.get("sha256")):
            yield receipts[key]


def recover(root: Path, catalog: str, *, settings=None, keep_editable=True) -> list[dict]:
    """Classify ordered jobs as ready, saved, pending import, or blocked."""
    manifest = load_manifest(root)
    root = Path(root).resolve(strict=True)
    if manifest["catalog_id"] != catalog or (root / "closed").exists():
        return []
    journals = {}
    for path in _records(root, "delivery", "*.json"):
        match = _JOURNAL.fullmatch(path.name)
        if not match or int(match[1]) >= len(manifest["selection"]):
            _quarantine(root, path)
            continue
        journals.setdefault(int(match[1]), []).append((int(match[2]), path))
    receipts = _receipts(root, catalog)
    settings = settings or Preferences().load()
    revisions = _revision_store(root, settings)
    rows = []
    deferred_discard = False
    for base in manifest["selection"]:
        index = base["index"]
        if _discarded(root, index):
            try:
                deferred_discard |= not _release_discarded(root, base, revisions)
            except _RECORD_ERRORS:
                deferred_discard = True
            continue
        quarantined = any((root / "quarantine").glob(f"delivery-{index}-*.json-*"))
        try:
            if quarantined:
                raise ValueError("The delivery journal was quarantined")
            latest = revisions.latest_revision(base["photo_id"])
            if index in journals and max(journals[index])[0] >= latest:
                revision, path = max(journals[index])
                row = _delivery_row(root, base, path, revision, receipts)
                checkpoint = None
                if keep_editable and revision == latest and revisions.has_current(base["photo_id"]):
                    checkpoint = revisions.current(base["photo_id"])
                if checkpoint and "result" in checkpoint:
                    pinned = _pinned(root, base)
                    if pinned["sha256"] != row["job"]["sha256"]:
                        raise ValueError("Delivery does not match the pinned Lightroom rendition")
                    delivery_job = row["job"]
                    approval_method = row["approval_method"]
                    _restore_checkpoint(row, pinned, checkpoint, revisions)
                    row["approval_method"] = approval_method
                    if row["status"] == "pending_import":
                        row["job"] = delivery_job
                elif row["status"] == "saved":
                    try:
                        row["cleanup_pending"] = not release_imported(
                            root, row["job"], revisions, settings.cleanup_after_import,
                        )
                    except _RECORD_ERRORS:
                        row["cleanup_pending"] = True
            else:
                pending = revisions.pending_import_command(base["photo_id"])
                rerun = pending is not None and pending[0] == "perform_import_processing"
                row = {"job": _pinned(root, base, allow_waiting=pending is not None and not rerun), "status": "ready"}
                checkpoint = revisions.current(base["photo_id"]) if pending is None else None
                if pending is not None:
                    _, revision = pending
                    history = revisions.availability(base["photo_id"], checkpoints=True)
                    history["past"] |= revisions.has_current(base["photo_id"])
                    if rerun:
                        job = initial_render_job(manifest, review.rendition_job(row["job"], revision))
                        row["import_processing"] = True
                    else:
                        job = review.original_job(row["job"], revision)
                        if pending[0] == "stop_initial":
                            row["stop_import"] = True
                    row.update(job=job, revision_history=history,
                               can_reset=revisions.can_reset(base["photo_id"], pending=True))
                elif checkpoint:
                    _restore_checkpoint(row, row["job"], checkpoint, revisions)
                else:
                    row["job"] = initial_render_job(manifest, row["job"])
                    # An interrupted first analysis can already have consumed revisions.
                    row["job"]["revision"] = max(
                        row["job"]["revision"], revisions.latest_revision(base["photo_id"]) + 1,
                    )
            if index in journals:
                row["prior_receipts"] = list(_prior_receipts(
                    base, journals[index], receipts, row["job"],
                ))
        except _RECORD_ERRORS as exc:
            unavailable = _io_failure(exc)
            message = f"{exc}. Reconnect storage and reopen recovery." if unavailable else str(exc)
            row = {
                "job": base, "status": "blocked", "error": message,
                "retain": unavailable or quarantined or index in journals,
            }
        rows.append(row)
    if not rows and not deferred_discard:
        delivery._write_record(root / "closed", b"")
    return rows


def _remove_owned(path):
    if path.is_symlink():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _release_transfer(root, index):
    for directory, name in (
        ("input", f"{index}.tif"), ("jobs", f"{index}.json"),
        ("incoming", f"{index}.json"), ("failures", f"{index}.json"),
    ):
        path = root / directory / name
        if not path.parent.is_symlink() and path.is_file() and not path.is_symlink():
            path.unlink()


def _release_analysis(root, index):
    cache = root / "input" / f"{index}.analysis"
    if not cache.parent.is_symlink():
        _remove_owned(cache)


def release_input(root, index):
    """Release the Lightroom transfer and its analysis cache."""
    _release_transfer(root, index)
    _release_analysis(root, index)


def _release_derived(root, index):
    _release_analysis(root, index)
    _remove_owned(root / f"render-{index}")


def _revision_store(root, settings):
    scratch = ScratchStore.from_settings(root, settings) if (root / ".scratch-index").exists() else None
    return RevisionStore(root, analysis_checkpoints=settings.analysis_checkpoints,
                         manual_undo_limit=settings.manual_undo_limit, scratch=scratch)


def release_imported(root, job, revisions, cleanup_after_import):
    """Release the confirmed revision's derived data and optional transfer."""
    index, photo, revision = job["index"], job["photo_id"], job["revision"]
    if revisions.latest_revision(photo) > revision:
        return False
    if cleanup_after_import:
        _release_transfer(root, index)
    _release_derived(root, index)
    return revisions.release(photo, revision)


def _discarded(root, index):
    path = root / f"discarded-{index}"
    return not path.is_symlink() and path.is_file()


def _release_discarded(root, job, revisions):
    _release_transfer(root, job["index"])
    _release_derived(root, job["index"])
    return revisions.release(job["photo_id"])


def discard_unsaved(root, *, settings=None):
    """Discard review work, preserving unsettled writes and their dependencies."""
    manifest = load_manifest(root)
    settings = settings or Preferences().load()
    rows = recover(root, manifest["catalog_id"], settings=settings, keep_editable=False)
    preserve = set()
    preserve_all_attempts = False
    retained = False
    revisions = _revision_store(root, settings)
    for row in rows:
        index = row["job"]["index"]
        if row["status"] == "pending_import" or (
            row["status"] == "blocked" and row["retain"]
        ):
            retained = True
            if row["status"] == "pending_import":
                preserve.add(Path(row["job"]["master"]))
            else:
                # Unknown journal ownership makes deleting attempt directories unsafe.
                preserve_all_attempts = True
            continue
        if row["status"] == "saved":
            retained |= row.get("cleanup_pending", False)
            continue
        delivery._write_record(root / f"discarded-{index}", b"")
    for job in manifest["selection"]:
        if _discarded(root, job["index"]):
            retained |= not _release_discarded(root, job, revisions)
    if not preserve_all_attempts:
        for attempt in _records(root, "attempts", "*"):
            try:
                owned = str(UUID(attempt.name)) == attempt.name
            except ValueError:
                owned = False
            if owned and not any(path.is_relative_to(attempt) for path in preserve):
                _remove_owned(attempt)
    if not retained:
        delivery._write_record(root / "closed", b"")


def recover_scratch(index_root, settings, session: str, photo: str) -> tuple[Path, ...]:
    """Find available scratch artifacts without altering Lightroom's transfer data."""
    return ScratchStore.from_settings(index_root, settings).locate(session, photo)
