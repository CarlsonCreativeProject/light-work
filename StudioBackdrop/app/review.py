"""Reduce session review events without performing rendering or catalog I/O."""

import re
from copy import deepcopy

from . import approval
from .history import change, edits_for, update_job

_IDENTITY = (
    "session_id",
    "catalog_id",
    "photo_id",
    "copy_id",
    "index",
    "source",
    "input",
    "revision",
)
_EDITABLE_SETTINGS = ("surface_settings", "background_settings", "frame_settings", "committed_frames")
IMPORT_COMMANDS = {"stop_initial", "revert_original", "perform_import_processing"}


def can_approve(row: dict) -> bool:
    return row.get("status") == "Needs Review" and (row.get("result") or {}).get("exportable", True)


def displayed_result(row: dict):
    result = row["result"]
    if result and not result.get("exportable", True):
        return row.get("last_valid_result", result)
    return result


def rendition_job(job: dict, revision: int) -> dict:
    """Keep the pinned Lightroom rendition and drop Lightwork settings and edits."""
    pinned = {field: job[field] for field in (*_IDENTITY, "version", "sha256") if field in job}
    return {**pinned, "revision": revision}


def original_job(job: dict, revision: int) -> dict:
    return {**rendition_job(job, revision), "original_only": True}


def apply_import_defaults(job: dict, background_default: str | None) -> dict:
    if background_default == "cleanup":
        return {**job, "background_settings": {"mode": "cleanup"}}
    return job


def is_plain_original(job: dict) -> bool:
    return job.get("original_only") is True and original_job(job, job["revision"]) == job


def deferred_original_result(job: dict) -> dict:
    """Use the verified Lightroom TIFF as the original review master."""
    return {**job, "master": job["input"], "approved_master_sha256": job["sha256"],
            "warnings": [], "timings": {}, "deferred_subject": True}


def _original_target(state, photo_id):
    row = state.get("photos", {}).get(photo_id)
    if not row or row.get("recovery_blocked") or row.get("rendition_failed"):
        return None
    key = _key(row["job"])
    if key in state["saving"]:
        return None
    return row


def can_stop_initial(state: dict, photo_id: str, *, include_finished: bool = False) -> bool:
    row = _original_target(state, photo_id)
    if not row or row["job"].get("original_only") or row.get("last_valid_result"):
        return False
    if row.get("edited") and not row.get("import_processing"):
        return False
    if _key(row["job"]) in state["receipts"]:
        return False
    if row["status"] == "Pending":
        return not row["error"] or bool(row.get("import_processing"))
    return bool(include_finished and row["status"] in {"Needs Review", "Reviewed"} and row["result"])


def can_revert_original(state: dict, photo_id: str) -> bool:
    row = _original_target(state, photo_id)
    if not row or row["status"] not in {"Needs Review", "Reviewed"} or not row["result"]:
        return False
    job = row["job"]
    return bool(job.get("sha256") and not is_plain_original(job))


def can_perform_import_processing(state: dict, photo_id: str) -> bool:
    row = _original_target(state, photo_id)
    return bool(row and row["status"] in {"Needs Review", "Reviewed"} and row["result"]
                and row["job"].get("sha256") and row["job"].get("original_only"))


def can_prepare_subject(state: dict, photo_id: str) -> bool:
    row = _original_target(state, photo_id)
    return bool(row and row["status"] in {"Needs Review", "Reviewed"}
                and (row["result"] or {}).get("deferred_subject"))


def import_targets(state, event):
    requested = event.get("targets")
    if not isinstance(requested, dict):
        return {}
    def eligible(photo_id):
        if event["type"] == "stop_initial":
            # A worker may have published the exact requested revision
            # after the UI showed it as pending and before Stop was received.
            return can_stop_initial(state, photo_id, include_finished=True)
        if event["type"] == "perform_import_processing":
            return can_perform_import_processing(state, photo_id)
        return can_revert_original(state, photo_id)

    return {photo_id: revision for photo_id, revision in requested.items()
            if isinstance(photo_id, str) and type(revision) is int and eligible(photo_id)
            and state["photos"][photo_id]["job"]["revision"] == revision}


def _apply_import_command(state, event):
    invalidated = set()
    for photo_id, revision in import_targets(state, event).items():
        row = state["photos"][photo_id]
        key = _key(row["job"])
        state["approvals"].pop(key, None)
        state["save_errors"].pop(key, None)
        invalidated.add(key)
        if event["type"] == "perform_import_processing":
            job = apply_import_defaults(rendition_job(row["job"], revision + 1), event.get("background_default"))
            row["import_processing"] = True
        else:
            job = original_job(row["job"], revision + 1)
            row.pop("import_processing", None)
        if event["type"] == "stop_initial":
            row["stop_import"] = True
        else:
            row.pop("stop_import", None)
        row.pop("subject_error", None)
        row.update(job=job, status="Pending", result=None, error=None, approval_method=None, edited=True)
        row.pop("mask_history", None)
        row.pop("last_valid_result", None)
    batch = state["approval_batch"]
    if batch and invalidated:
        batch["keys"] = tuple(key for key in batch["keys"] if key not in invalidated)
        for key in invalidated:
            batch["warnings"].pop(key, None)


def _key(record: dict) -> tuple | None:
    session = record.get("session_id")
    photo = record.get("photo_id")
    revision = record.get("revision")
    if (
        not isinstance(session, str)
        or not session
        or not isinstance(photo, str)
        or not photo
    ):
        return None
    if type(revision) is not int or revision < 1:
        return None
    return session, photo, revision


def _initial_state(jobs: list[dict], recovered=()) -> dict:
    photos = {}
    if jobs:
        session = jobs[0]["session_id"]
        catalog = jobs[0]["catalog_id"]
        for job in jobs:
            identity = _key(job)
            if (
                identity is None
                or job["session_id"] != session
                or job["catalog_id"] != catalog
                or job["photo_id"] in photos
            ):
                raise ValueError("Expected unique photos from one session and catalog")
            photos[job["photo_id"]] = {
                "job": deepcopy(job),
                "status": "Pending",
                "result": None,
                "error": None,
                "approval_method": None,
            }
    state = {
        "photos": photos,
        "approvals": {},
        "approval_batch": None,
        "approval_request": 0,
        "intelligent_approval": False,
        "saving": {},
        "save_attempts": {},
        "save_batch": {},
        "receipts": {},
        "save_errors": {},
    }
    for restored in recovered:
        job = restored["job"]
        status = restored["status"]
        key = _key(job)
        row = photos[job["photo_id"]]
        for receipt in restored.get("prior_receipts", ()):
            prior = _key(receipt) if isinstance(receipt, dict) else None
            if prior and prior[:2] == key[:2] and prior[2] < key[2]:
                state["receipts"][prior] = deepcopy(receipt)
        if "revision_history" in restored:
            row["revision_history"] = restored["revision_history"]
            row["can_reset"] = restored.get("can_reset", False)
        if restored.get("checkpoint"):
            _restore(row, restored["checkpoint"])
        if status == "blocked":
            row.update(error=restored["error"], recovery_blocked=True)
        elif status in {"saved", "pending_import"}:
            row.update(status="Reviewed", approval_method=restored.get("approval_method", "manual"))
            if status == "saved":
                state["receipts"][key] = restored["receipt"]
            else:
                if row["result"]:
                    _approve(state, row, key, row["approval_method"])
                state["saving"][key] = job
                state["save_attempts"][key] = f"recovery-{job['session_id']}"
        else:
            row["recovered_unsaved"] = True
            if restored.get("checkpoint") and restored.get("approval_method") in {"manual", "automatic"}:
                _approve(state, row, key, restored["approval_method"])
            if restored.get("import_processing"):
                row.update(import_processing=True, edited=True)
            if restored.get("stop_import"):
                row["stop_import"] = True
    return state


def _approve(state: dict, row: dict, key: tuple, method="manual") -> None:
    row["status"] = "Reviewed"
    row["approval_method"] = method
    state["approvals"][key] = deepcopy(row["result"])


def _try_automatic_approval(state, row, key):
    if not state["intelligent_approval"]:
        return
    job = row["job"]
    edited = (
        row.get("edited") or bool(edits_for(job))
        or any(job.get(field) for field in ("surface_settings", "frame_settings", "committed_frames"))
        or job.get("background_settings", {}) not in ({}, {"mode": "cleanup"})
        or any(job.get(field) is not None
               for field in ("foreground_mask", "shadow_mask", "floor_start", "backdrop_box"))
    )
    if approval.eligible(row["result"], {
        "opt_in": True,
        "current_revision": job["revision"],
        "manual_hold": row.get("manual_hold") or row.get("recovered_unsaved"),
        "edited": edited,
        "calibrations": approval.CALIBRATIONS,
        "runtime_identity": approval.runtime_identity(),
    }):
        _approve(state, row, key, "automatic")


def approval_keys(state: dict, photo_ids=None) -> tuple:
    """Capture the eligible revisions in the caller's current review snapshot."""
    photos = state.get("photos", {})
    selected = photos if photo_ids is None else set(photo_ids)
    return tuple(
        _key(row["job"])
        for photo_id, row in photos.items()
        if photo_id in selected and can_approve(row)
    )


def _prepare_approval(state: dict, event: dict) -> None:
    requested = set(event.get("approval_keys", ()))
    candidates = {
        key: state["photos"][key[1]]["result"].get("warnings", [])
        for key in approval_keys(state)
        if key in requested
    }
    state["approval_request"] += 1
    state["approval_batch"] = {
        "request_id": state["approval_request"],
        "keys": tuple(candidates),
        "warnings": {
            key: deepcopy(warnings) for key, warnings in candidates.items() if warnings
        },
    }


def _confirm_approval(state: dict, event: dict) -> None:
    batch = state["approval_batch"]
    if not batch or event.get("request_id") != batch["request_id"]:
        return
    if batch["warnings"] and event.get("accept_warnings") is not True:
        return

    for key in batch["keys"]:
        row = state["photos"][key[1]]
        if _key(row["job"]) == key and can_approve(row):
            _approve(state, row, key)
    state["approval_batch"] = None


def save_snapshot(state: dict) -> dict:
    """Capture the exact eligible results in the displayed review state."""
    return {
        key: deepcopy(result)
        for key, result in state.get("approvals", {}).items()
        if key not in state["saving"] and key not in state["receipts"]
    }


def _start_save(state: dict, event: dict) -> None:
    available = save_snapshot(state)
    requested = event.get("snapshot", available)
    attempt = event.get("attempt_id")
    overwrites = event.get("overwrite_receipts", {})
    if not isinstance(overwrites, dict):
        return
    batch = {
        key: result for key, result in available.items() if requested.get(key) == result
    }
    for key, result in tuple(batch.items()):
        if key in overwrites:
            receipt = overwrites[key]
            prior = _key(receipt) if isinstance(receipt, dict) else None
            if (not prior or prior[:2] != key[:2] or prior[2] >= key[2]
                    or state["receipts"].get(prior) != receipt):
                del batch[key]
                continue
        state["saving"][key] = deepcopy(result)
        if key in overwrites:
            state["saving"][key]["overwrite_receipt"] = deepcopy(receipt)
        state["saving"][key]["approval_method"] = state["photos"][key[1]]["approval_method"]
        if "export_settings" in event:
            state["saving"][key]["export_settings"] = deepcopy(event["export_settings"])
        state["save_attempts"][key] = attempt
        state["save_errors"].pop(key, None)
    state["save_batch"] = batch


def _finish_save(state: dict, event: dict) -> None:
    if event["type"] == "receipt":
        receipt = event["receipt"]
        key = _key(receipt)
        snapshot = state["saving"].get(key)
        path = receipt.get("final_path")
        if (
            snapshot is None
            or receipt.get("attempt_id") != state["save_attempts"][key]
            or receipt.get("ok", True) is not True
            or receipt.get("index", snapshot["index"]) != snapshot["index"]
            or receipt.get("catalog_id", snapshot["catalog_id"])
            != snapshot["catalog_id"]
            or not isinstance(path, str)
            or not path
        ):
            return
        state["receipts"][key] = deepcopy(receipt)
    else:
        # Release only after a definitive failure before publication. Import retries keep the lock.
        key = _key(event)
        if (
            key not in state["saving"]
            or event.get("attempt_id") != state["save_attempts"][key]
            or not event.get("error")
        ):
            return
        state["save_errors"][key] = event["error"]
    del state["saving"][key]
    del state["save_attempts"][key]


def _matches_job(record: dict, job: dict) -> bool:
    return type(record.get("index")) is int and all(
        field in record and record[field] == job[field] for field in _IDENTITY
    )


def _has_artifacts(result: dict) -> bool:
    if result.get("deferred_subject"):
        return (result.get("original_only") is True and result.get("master") == result.get("input")
                and result.get("approved_master_sha256") == result.get("sha256")
                and isinstance(result.get("warnings"), list) and isinstance(result.get("timings"), dict))
    return (
        all(
            isinstance(result.get(field), str) and result[field]
            for field in ("master", "alpha", "diagnostics")
        )
        and isinstance(result.get("warnings"), list)
        and isinstance(result.get("timings"), dict)
    )


def _restore(row, checkpoint):
    row.update(
        job=deepcopy(checkpoint["job"]),
        result=deepcopy(checkpoint["result"]),
        status="Needs Review",
        approval_method=None,
        error=None,
        edited=True,
    )
    row.pop("last_valid_result", None)
    row.pop("import_processing", None)
    row.pop("stop_import", None)
    row.pop("subject_error", None)


def _apply_photo_event(state: dict, event: dict) -> None:
    kind = event["type"]
    record_name = {"ready": "job", "complete": "result", "subject_prepared": "result",
                   "fail": "failure"}.get(kind)
    record = event if record_name is None else event[record_name]
    key = _key(record)
    if key is None:
        return
    row = state["photos"].get(key[1])
    if row is None or key != _key(row["job"]) or key in state["saving"]:
        return
    job = row["job"]
    if row.get("recovery_blocked") or (key in state["receipts"] and not row["result"]):
        return

    if kind == "restore":
        checkpoint = event["checkpoint"]
        target, result = checkpoint["job"], checkpoint["result"]
        if (
            type(target.get("revision")) is int and target["revision"] > key[2]
            and target.get("sha256") == job.get("sha256") == result.get("sha256")
            and _matches_job(target, {**job, "revision": target["revision"]})
            and _matches_job(result, target) and _has_artifacts(result)
        ):
            state["approvals"].pop(key, None)
            state["save_errors"].pop(key, None)
            _restore(row, checkpoint)
            row.pop("mask_history", None)
    elif kind == "ready" and row["status"] == "Pending" and row["error"] is None:
        digest = record.get("sha256")
        if (
            _matches_job(record, job)
            and isinstance(digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", digest)
            and job.get("sha256", digest) == digest
        ):
            row["job"] = deepcopy(record)
    elif kind == "complete" and row["status"] == "Pending" and row["error"] is None:
        if (
            job.get("sha256")
            and _matches_job(record, job)
            and record.get("sha256") == job["sha256"]
            and _has_artifacts(record)
            and (not record.get("deferred_subject") or row.get("stop_import") and is_plain_original(job))
        ):
            row["status"] = "Needs Review"
            row["result"] = deepcopy(record)
            if record.get("exportable", True):
                row.pop("last_valid_result", None)
            row.pop("stop_import", None)
            _try_automatic_approval(state, row, key)
    elif kind == "subject_prepared" and can_prepare_subject(state, key[1]):
        prior = row["result"]
        if (_matches_job(record, job) and _has_artifacts(record) and record.get("exportable", True)
                and not record.get("deferred_subject") and record.get("sha256") == job["sha256"]
                and record.get("master") == prior["master"]
                and record.get("approved_master_sha256") == prior["approved_master_sha256"]):
            row["result"] = deepcopy(record)
            row.pop("subject_error", None)
    elif kind == "subject_failed" and can_prepare_subject(state, key[1]):
        row["subject_error"] = event["error"]
    elif kind == "prepare_subject" and can_prepare_subject(state, key[1]):
        row.pop("subject_error", None)
    elif kind == "fail" and row["status"] == "Pending" and row["error"] is None:
        if record.get("index") == job["index"] and record.get("error"):
            row["error"] = record["error"]
            if event.get("rendition_failed"):
                row["rendition_failed"] = True
    elif kind in ("edit", "undo") or (kind == "retry" and row["error"] and not row.get("rendition_failed")):
        if kind != "retry" and row["error"] is not None:
            return
        request = event.get("mask_change")
        settings = {field: event[field] for field in _EDITABLE_SETTINGS if field in event}
        if kind == "edit" and "quality" in event and not settings and request is None:
            return
        if row.get("rendition_failed") and settings:
            return
        if kind == "undo" and event.get("mask_history"):
            request = {"action": "undo"}
        if request is not None:
            changed = change(edits_for(job), row.get("mask_history", {}), request)
            if changed is None:
                return
            edits, row["mask_history"] = changed
            job = update_job(job, edits)
        if settings:
            if request is None and all(value == job.get(field, {}) for field, value in settings.items()):
                return
            job = {**job, **deepcopy(settings)}
        state["approvals"].pop(key, None)
        if row["result"] and row["result"].get("exportable", True):
            row["last_valid_result"] = row["result"]
        row.update(
            job={**job, "revision": key[2] + 1},
            status="Pending",
            result=None,
            error=None,
            approval_method=None,
        )
        if kind != "retry":
            row["edited"] = True
            row.pop("import_processing", None)
            row.pop("stop_import", None)
            row.pop("subject_error", None)
    elif kind == "approve" and can_approve(row):
        _approve(state, row, key)
    elif kind == "mark_needs_review" and key not in state["receipts"]:
        row["manual_hold"] = True
        if row["result"] is None:
            return
        state["approvals"].pop(key, None)
        state["save_errors"].pop(key, None)
        row.update(status="Needs Review", approval_method=None)
        batch = state["approval_batch"]
        if batch and key in batch["keys"]:
            batch["keys"] = tuple(
                candidate for candidate in batch["keys"] if candidate != key
            )
            batch["warnings"].pop(key, None)


def reduce(state: dict, event: dict) -> dict:
    """Apply one event and return independent state.

    Initialize with the ordered jobs from the session manifest. Install each
    verified job with ready before submitting its complete or fail record.
    Photo actions carry session_id, photo_id and revision. Approve Selected/All
    capture approval_keys from the displayed state, then submit prepare_approval
    with those keys and confirm_approval with the returned request_id.
    Consume save_batch only on save_reviewed, then deliver a receipt for each
    successful import or a save_failed event for a definite pre-publication failure.
    """
    kind = event["type"]
    if kind == "initialize":
        if state:
            raise ValueError("Review state is already initialized")
        return _initial_state(event["jobs"], event.get("recovered", ()))

    updated = deepcopy(state)
    if kind in IMPORT_COMMANDS:
        _apply_import_command(updated, event)
    elif kind == "prepare_approval":
        _prepare_approval(updated, event)
    elif kind == "unapprove":
        # Apply one snapshot, retaining the same revision and delivery guards as
        # the individual action. Already unapproved photos keep their state.
        for session, photo, revision in event["approval_keys"]:
            if (session, photo, revision) in updated["approvals"]:
                _apply_photo_event(updated, {
                    "type": "mark_needs_review", "session_id": session,
                    "photo_id": photo, "revision": revision,
                })
    elif kind == "set_intelligent_approval":
        updated["intelligent_approval"] = event.get("enabled") is True and approval.available()
    elif kind == "confirm_approval":
        _confirm_approval(updated, event)
    elif kind == "cancel_approval":
        batch = updated["approval_batch"]
        if batch and event.get("request_id") == batch["request_id"]:
            updated["approval_batch"] = None
    elif kind == "save_reviewed":
        _start_save(updated, event)
    elif kind in ("receipt", "save_failed"):
        _finish_save(updated, event)
    else:
        _apply_photo_event(updated, event)
    return updated
