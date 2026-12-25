"""Sparse undo and redo for photo-local mask and repair operations."""

import json
import os
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from .delivery import _private_directory, _sync_directory, _write_record
from .preferences import MANUAL_UNDO_LIMIT, MAX_MANUAL_UNDO_STEPS



def edits_for(job):
    """Recover the chronological stack, including older mask-only sessions."""
    return job.get("edit_stack", [*job.get("mask_edits", ()), *job.get("repair_edits", ())])


def update_job(job, edits):
    """Keep the render inputs partitioned while retaining interleaved undo order."""
    return {**job, "edit_stack": edits,
            "mask_edits": [edit for edit in edits if "mask" in edit],
            "repair_edits": [edit for edit in edits if "mask" not in edit]}


def change(edits, history, request):
    """Apply a stack command and return the updated stack and reversible deltas."""
    edits = list(edits)
    past = list(history.get("past", ()))
    future = list(history.get("future", ()))
    action = request["action"]

    def apply(index, before, after):
        if before is None:
            edits.insert(index, after)
        elif after is None:
            del edits[index]
        else:
            edits[index] = after

    if action == "undo" and past:
        index, before, after = past.pop()
        apply(index, after, before)
        future.append((index, before, after))
    elif action == "redo" and future:
        index, before, after = future.pop()
        apply(index, before, after)
        past.append((index, before, after))
    elif action in {"add", "replace", "visibility", "delete"}:
        index = len(edits) if action == "add" else request["index"]
        if not 0 <= index < len(edits) and action != "add":
            return None
        before = edits[index] if action != "add" else None
        if action == "delete":
            after = None
        elif action == "visibility":
            after = {**before, "visible": not before["visible"]}
        else:
            after = {**request["edit"], "visible": before["visible"] if before else True}
        if before == after:
            return None
        apply(index, before, after)
        past.append((index, before, after))
        future.clear()
    else:
        return None
    return edits, {"past": past, "future": future}


def _walk(value, transform):
    if isinstance(value, dict):
        return {key: _walk(item, transform) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_walk(item, transform) for item in value]
    return transform(value)


def _attempt_name(value):
    try:
        return str(UUID(value, version=4)) == value
    except (TypeError, ValueError):
        return False


def _artifact(directory, relative):
    path = directory
    for part in relative.parts:
        if part == "..":
            return None
        path = path / part
        if path.is_symlink():
            return None
    return path if path.exists() else None


class RevisionStore:
    """Atomically publish complete snapshots with shared immutable artifacts."""

    def __init__(self, root, *, analysis_checkpoints=3, manual_undo_limit=MANUAL_UNDO_LIMIT, scratch=None):
        if not 1 <= analysis_checkpoints <= 10:
            raise ValueError("Expected 1–10 analysis checkpoints")
        self.root = Path(root)
        self.analysis_checkpoints = analysis_checkpoints
        self.manual_undo_limit = manual_undo_limit
        self.scratch = scratch

    @property
    def manual_undo_limit(self):
        return self._manual_undo_limit

    @manual_undo_limit.setter
    def manual_undo_limit(self, steps):
        if type(steps) is not int or not 1 <= steps <= MAX_MANUAL_UNDO_STEPS:
            raise ValueError(f"Expected 1–{MAX_MANUAL_UNDO_STEPS} manual undo steps")
        self._manual_undo_limit = steps

    def _path(self, photo):
        key = sha256(photo.encode()).hexdigest()
        return self.root / "revisions" / f"{key}.json"

    def _read(self, photo):
        path = self._path(photo)
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Expected a private revision index")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"entries": [], "cursor": -1, "revision": 0, "owned": []}

    def _write(self, photo, index):
        _private_directory(self.root, "revisions")
        _write_record(self._path(photo), json.dumps(index, allow_nan=False).encode())

    def _directories(self, photo):
        return self.scratch.locate(self.root.name, photo) if self.scratch else ()

    def _encoded(self, state, directories):
        def encode(value):
            if isinstance(value, str) and Path(value).is_absolute():
                path = Path(value)
                for directory in directories:
                    if path.is_relative_to(directory):
                        relative = path.relative_to(directory)
                        if relative.parts and _attempt_name(relative.parts[0]):
                            return {"$scratch_artifact": relative.as_posix()}
            return value
        return _walk(state, encode)

    def _decoded(self, state, directories):
        def decode(value):
            if isinstance(value, dict) and set(value) == {"$scratch_artifact"}:
                relative = Path(value["$scratch_artifact"])
                if not relative.is_absolute() and relative.parts and _attempt_name(relative.parts[0]):
                    for directory in directories:
                        path = _artifact(directory, relative)
                        if path is not None:
                            return str(path)
                raise FileNotFoundError("A revision artifact is unavailable. Reconnect its scratch disk.")
            if isinstance(value, dict):
                return {key: decode(item) for key, item in value.items()}
            if isinstance(value, list):
                return [decode(item) for item in value]
            return value
        return decode(state)

    @staticmethod
    def _references(entries):
        paths = set()

        def visit(value):
            if isinstance(value, dict):
                if set(value) == {"$scratch_artifact"}:
                    paths.add(Path(value["$scratch_artifact"]).parts[0])
                for item in value.values():
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)

        visit(entries)
        return paths

    def _collect(self, photo, index):
        active = self._references([index["entries"], self._baseline(index)])
        remaining = set(index["owned"])
        for name in remaining - active:
            if self.scratch.remove_attempt(self.root.name, photo, name):
                remaining.remove(name)
        if len(remaining) != len(index["owned"]):
            self._write(photo, {**index, "owned": sorted(remaining)})

    @staticmethod
    def _sync_attempts(attempts, directories):
        for name in attempts:
            attempt = next(
                (path for directory in directories if (path := _artifact(directory, Path(name)))),
                None,
            )
            if attempt is None:
                raise FileNotFoundError("The rendered attempt is unavailable on the scratch disk")
            for root, _, filenames in os.walk(attempt, topdown=False):
                for filename in filenames:
                    path = Path(root) / filename
                    if path.is_symlink() or not path.is_file():
                        continue
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                _sync_directory(root)
            _sync_directory(attempt.parent)

    def _limit(self, entries):
        analysis = manual = 0
        for position in range(len(entries) - 1, -1, -1):
            if entries[position]["kind"] == "analysis":
                analysis += 1
                if analysis > self.analysis_checkpoints:
                    return entries[position + 1:]
            elif position:
                manual += 1
                if manual > self.manual_undo_limit:
                    return entries[position:]
        return entries

    @staticmethod
    def _baseline(index):
        if index.get("baseline") is not None:
            return index["baseline"]
        # Older indexes did not pin a baseline. Revision 1 identifies an
        # original automatic result that still survives in the undo history.
        entries = index["entries"]
        if entries:
            state = entries[0]["state"]
            job = state.get("job", {})
            if ("baseline" not in index and entries[0]["kind"] == "analysis"
                    and "result" in state and job.get("revision") == 1):
                return state
            # A 0.0.10 session that skipped cleanup started with a manual
            # checkpoint. A retained, untouched original is an exact reset target.
            identity = {"session_id", "catalog_id", "photo_id", "copy_id", "index",
                        "source", "input", "revision", "version", "sha256", "original_only"}
            if "result" in state and job.get("original_only") is True and not (job.keys() - identity):
                return state
        return None

    @staticmethod
    def _restorable(index, baseline, pending):
        if baseline is None or index["cursor"] < 0:
            return False
        if pending:
            return True
        current = index["entries"][index["cursor"]]["state"]
        return any(
            {k: v for k, v in current[field].items() if k != "revision"}
            != {k: v for k, v in baseline[field].items() if k != "revision"}
            for field in ("job", "result")
        )

    def record(self, photo: str, revision: int, kind: str, state: dict, *, enrich_subject: bool = False) -> None:
        if kind not in {"manual", "analysis", "retry"}:
            raise ValueError("Invalid revision kind")
        index = self._read(photo)
        if revision < index["revision"]:
            raise ValueError("Cannot record an obsolete revision")
        directories = self._directories(photo)
        entry = {"kind": kind, "state": self._encoded(state, directories)}
        self._decoded(entry["state"], directories)
        baseline = self._baseline(index)
        command = self._pending_import_command(index)
        if "job" in state and "result" in state and (
            command in {"stop_initial", "perform_import_processing"}
            or not index["entries"] and (kind == "analysis" or state["job"].get("original_only"))
        ):
            baseline = entry["state"]
        entries = index["entries"][:index["cursor"] + 1]
        if enrich_subject:
            if (not entries or index["revision"] != revision
                    or not entries[-1]["state"]["result"].get("deferred_subject")):
                raise ValueError("Subject preparation no longer matches the active original")

            def add_subject(checkpoint):
                if not checkpoint or not checkpoint["result"].get("deferred_subject"):
                    return checkpoint
                job = checkpoint["job"]
                if {**job, "revision": revision} != entry["state"]["job"]:
                    return checkpoint
                # Reset and Undo may refer to the same untouched original
                # at several history positions. They can share one subject mask.
                return {"job": job, "result": {**entry["state"]["result"], "revision": job["revision"]}}

            entries = [{**old, "state": add_subject(old["state"])} for old in index["entries"]]
            baseline = add_subject(baseline)
            cursor = index["cursor"]
        elif kind == "retry" and entries and state.get("job") and entries[-1]["state"].get("job"):
            before = entries[-1]["state"]["job"]
            after = entry["state"]["job"]
            if {k: v for k, v in before.items() if k != "revision"} == {
                k: v for k, v in after.items() if k != "revision"
            }:
                # A retry of the already committed contents retains its redo branch.
                entry["kind"] = entries[-1]["kind"]
                entries = [*entries[:-1], entry, *index["entries"][index["cursor"] + 1:]]
                cursor = index["cursor"]
            else:
                entries = self._limit([*entries, {**entry, "kind": "manual"}])
                cursor = len(entries) - 1
        else:
            entries = self._limit([*entries, entry])
            cursor = len(entries) - 1
        old_owned = set(index["owned"])
        added = self._references([entry]) - old_owned
        self._sync_attempts(added, directories)
        owned = old_owned | added
        updated = {"entries": entries, "cursor": cursor, "revision": revision,
                   "owned": sorted(owned), "baseline": baseline}
        if enrich_subject and "approval" in index:
            updated["approval"] = index["approval"]
        self._write(photo, updated)
        # The snapshot is already durable. A failed cleanup leaves an indexed orphan.
        try:
            if self.scratch:
                self._collect(photo, updated)
        except OSError:
            pass

    def advance(self, photo: str, revision: int, *, import_command: str | None = None) -> None:
        index = self._read(photo)
        if revision > index["revision"]:
            updated = {**index, "revision": revision, "approval": None}
            updated.pop("pending_original", None)
            if import_command:
                updated["pending_import_command"] = import_command
            else:
                updated.pop("pending_import_command", None)
            self._write(photo, updated)

    @staticmethod
    def _pending_import_command(index: dict) -> str | None:
        command = index.get("pending_import_command")
        if command in ("stop_initial", "revert_original", "perform_import_processing"):
            return command
        # Accept a pending original saved by Lightwork 0.0.10.
        if type(index.get("pending_original")) is int and index["pending_original"] >= 2:
            if index["pending_original"] == index["revision"]:
                return "revert_original"
        return None

    def pending_import_command(self, photo: str) -> tuple[str, int] | None:
        index = self._read(photo)
        if command := self._pending_import_command(index):
            return command, index["revision"]
        return None

    def availability(self, photo: str, *, checkpoints: bool = False) -> dict:
        index = self._read(photo)
        cursor = index["cursor"]
        entries = index["entries"]
        available = {"past": cursor > 0, "future": cursor + 1 < len(entries)}
        if checkpoints:
            # The stored revision identifies a checkpoint even after Undo
            # restores it under a new, monotonically increasing job revision.
            available["checkpoints"] = {
                name: entries[position]["state"]["job"]["revision"]
                for name, position in (("past", cursor - 1), ("current", cursor), ("future", cursor + 1))
                if 0 <= position < len(entries)
            }
        return available

    def has_current(self, photo: str) -> bool:
        return self._read(photo)["cursor"] >= 0

    def can_reset(self, photo: str, *, pending: bool = False) -> bool:
        index = self._read(photo)
        return self._restorable(index, self._baseline(index), pending)

    def reset(self, photo: str, *, pending: bool = False) -> dict | None:
        index = self._read(photo)
        baseline = self._baseline(index)
        if not self._restorable(index, baseline, pending):
            return None
        revision = index["revision"] + 1
        target = self._decoded(baseline, self._directories(photo))
        for field in ("job", "result"):
            target[field]["revision"] = revision
        # A pending edit can be canceled while the committed result is
        # already the baseline. In that case there is no new undo step.
        if not self._restorable(index, baseline, False):
            self.advance(photo, revision)
        else:
            self.record(photo, revision, "manual", target)
        return target

    def latest_revision(self, photo: str) -> int:
        return self._read(photo)["revision"]

    def set_approval(self, photo: str, revision: int, method: str | None) -> None:
        index = self._read(photo)
        if index["revision"] == revision and index["cursor"] >= 0:
            self._write(photo, {**index, "approval": method})

    def approval_method(self, photo: str) -> str | None:
        method = self._read(photo).get("approval")
        return method if method in ("manual", "automatic") else None

    def release(self, photo: str, revision: int | None = None) -> bool:
        """Release owned artifacts and history, leaving the index intact for a retry."""
        path = self._path(photo)
        index = self._read(photo)
        if revision is not None and index["revision"] > revision:
            return False
        if self.scratch and not self.scratch.cleanup(self.root.name, photo):
            return False
        path.unlink(missing_ok=True)
        return True

    def _snapshot(self, index, cursor, directories):
        state = self._decoded(index["entries"][cursor]["state"], directories)
        for key in ("job", "result"):
            if key in state:
                state[key]["revision"] = index["revision"]
        return state

    def current(self, photo: str) -> dict | None:
        index = self._read(photo)
        if index["cursor"] == -1:
            return None
        return self._snapshot(index, index["cursor"], self._directories(photo))

    def restore(self, photo: str, direction: int) -> dict | None:
        if direction not in {-1, 0, 1}:
            raise ValueError("Expected an undo or redo direction")
        index = self._read(photo)
        cursor = index["cursor"] + direction
        if not 0 <= cursor < len(index["entries"]):
            return None
        updated = {**index, "cursor": cursor, "revision": index["revision"] + 1, "approval": None}
        updated.pop("pending_original", None)
        updated.pop("pending_import_command", None)
        state = self._snapshot(updated, cursor, self._directories(photo))
        self._write(photo, updated)
        return state
