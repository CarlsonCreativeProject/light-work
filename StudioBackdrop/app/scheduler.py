"""Monitor Lightroom handoffs and supervise isolated rendering attempts."""

import json
import multiprocessing
import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from errno import ENOSPC
from multiprocessing.connection import Connection
from pathlib import Path
from queue import Empty, Queue
from time import monotonic
from uuid import UUID, uuid4

from PySide6.QtCore import QThread, Signal

from . import protocol, review
from .history import RevisionStore
from .preferences import Preferences
from .scratch import ScratchStore, ScratchUnavailable

_JOB_FIELDS = (
    "version",
    "session_id",
    "catalog_id",
    "photo_id",
    "copy_id",
    "index",
    "source",
    "input",
    "revision",
)
_STORAGE_HEADROOM = 512 * 1024**2


def _interactive(row):
    return bool(row.get("edited") and row.get("last_valid_result")
                and not row.get("import_processing"))


def _overlap_budget(job, previous=None):
    """Budget remaining work against currently available RAM, including model overhead."""
    from .worker import _tiff_format

    height, width, _ = _tiff_format(Path(job["input"]))[0]
    pixels = height * width
    if job.get("committed_frames") or job.get("frame_settings"):
        # Include expanded canvases and cold replay in the estimate.
        pixels += max(0, _attempt_storage(job) - pixels * 52) // 32
    if previous and previous.get("local_base") and not job.get("committed_frames"):
        from .quick_render import LOCAL_TOOLS, _base_available

        edits = job.get("repair_edits", ())
        if (edits and all(edit["kind"] in LOCAL_TOOLS for edit in edits)
                and _base_available(previous["local_base"])):
            return 1536 * 1024**2 + 70 * pixels
    return 3 * 1024**3 + 180 * pixels


def _can_overlap(background, foreground, previous, *, import_pid=None):
    import psutil

    if (os.cpu_count() or 1) < 8:
        return False
    try:
        import_budget = _overlap_budget(background)
        if import_pid is not None:
            # Current availability already reflects resident allocations. Keep
            # at least 40% in reserve for later stages and reclaimable mappings.
            resident = psutil.Process(import_pid).memory_info().rss
            import_budget -= min(resident, import_budget * 0.6)
        required = import_budget + _overlap_budget(foreground, previous)
        return required <= psutil.virtual_memory().available * 0.7
    except (psutil.Error, OSError, ValueError, TypeError, KeyError, MemoryError, OverflowError):
        return False


def _attempt_storage(job):
    """Estimate additional space from decoded pixels, including native masks."""
    from .composition import Frame
    from .worker import _tiff_format

    try:
        (height, width, _), _, _, _ = _tiff_format(Path(job["input"]))
    except (OSError, ValueError, MemoryError):
        # Leave malformed inputs to the existing renderer validation.
        return 0
    estimate = height * width * 52
    # Cold replay can materialize successive committed canvases before the
    # final live frame. Percentages are relative to the preceding canvas.
    for commit in job.get("committed_frames", ()):
        try:
            frame = Frame.from_settings(commit["settings"], (height, width))
        except (KeyError, ValueError, TypeError, OverflowError):
            return estimate
        height, width = frame.height, frame.width
        estimate += height * width * 32
    if job.get("frame_settings"):
        try:
            frame = Frame.from_settings(job["frame_settings"], (height, width))
        except (ValueError, TypeError, OverflowError):
            pass  # The renderer reports invalid framing and processes the source frame.
        else:
            if not frame.identity:
                estimate += frame.height * frame.width * 32
    return estimate


def load_manifest(root: Path) -> dict:
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Expected a private session directory")
    root = root.resolve(strict=True)
    path = root / "session.json"
    if path.is_symlink():
        raise ValueError("Expected a private session manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("version")) is not int
        or manifest["version"] != 1
        or manifest.get("background_default", "seamless") not in ("seamless", "cleanup")
        or manifest.get("session_id") != root.name
        or str(UUID(root.name)) != root.name
        or not isinstance(manifest.get("catalog_id"), str)
        or not Path(manifest["catalog_id"]).is_absolute()
        or not isinstance(manifest.get("selection"), list)
        or type(manifest.get("active_index")) is not int
        or not 0 <= manifest["active_index"] < len(manifest["selection"])
    ):
        raise ValueError("Invalid Light Work session manifest")

    photo_ids = set()
    for index, job in enumerate(manifest["selection"]):
        if (
            not isinstance(job, dict)
            or set(job) != set(_JOB_FIELDS)
            or type(job["version"]) is not int
            or job["version"] != 1
            or job["session_id"] != root.name
            or job["catalog_id"] != manifest["catalog_id"]
            or type(job["index"]) is not int
            or job["index"] != index
            or type(job["revision"]) is not int
            or job["revision"] != 1
            or any(
                not isinstance(job[field], str) or not job[field] or "\0" in job[field]
                for field in ("photo_id", "copy_id", "source", "input")
            )
            or job["photo_id"] in photo_ids
            or not Path(job["source"]).is_absolute()
            or not Path(job["input"]).is_absolute()
            or Path(job["input"]).resolve() != root / "input" / f"{index}.tif"
        ):
            raise ValueError(f"Invalid selection entry {index}")
        photo_ids.add(job["photo_id"])
    return manifest


def initial_render_job(manifest: dict, job: dict) -> dict:
    """Resolve the session default without changing Lightroom's immutable record."""
    return review.apply_import_defaults(job, manifest.get("background_default"))


def dispatch(jobs: list[dict], command: dict) -> list[dict]:
    """Apply a queue command to ready jobs, preserving other jobs' order."""
    kind = command["type"]
    if kind == "pause":
        return []
    photo_id = command.get("photo_id")
    if kind == "cancel":
        return [job for job in jobs if job["photo_id"] != photo_id]
    if kind in {"prioritize", "retry"}:
        return sorted(jobs, key=lambda job: job["photo_id"] != photo_id)
    return list(jobs)


def _render(job, attempt, stage_callback, *, previous=None, preview_callback=None):
    from .quick_render import render_revision

    return render_revision(job, attempt, stage_callback, previous, preview_callback=preview_callback)


@contextmanager
def _attempt_environment(attempt):
    directory = str(attempt.parent)
    settings = dict.fromkeys(("TMPDIR", "TMP", "TEMP"), directory)
    if getattr(sys, "frozen", False):
        # Keep JIT artifacts out of the installed bundle.
        settings["NUMBA_CACHE_DIR"] = str(attempt.parent.parent / "numba-cache")
    original = {key: os.environ.get(key) for key in settings}
    cwd, tempdir = Path.cwd(), tempfile.tempdir
    os.chdir(directory)
    try:
        os.environ.update(settings)
        tempfile.tempdir = directory
        yield
    finally:
        os.chdir(cwd)
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        tempfile.tempdir = tempdir


def _run_attempt(renderer, job, attempt, output, *, warm=False):
    try:
        with _attempt_environment(attempt):
            upcoming = pending = None

            def stage(name, elapsed):
                nonlocal upcoming, pending
                output.send(("stage", (name, elapsed)))
                if (warm and upcoming is None and name in ("matte", "boundary", "repair")
                        and output.poll()):
                    # The parent may have verified another Lightroom export during inference.
                    tag, upcoming = output.recv()
                    if tag != "prepare":
                        raise ValueError("Unexpected queue message")
                    from . import selection_queue
                    pending = selection_queue.start(upcoming)
                # Only the render thread writes to the pipe. An early preview is
                # transient and never publishes a result or an approval.
                if pending is not None and pending.done():
                    if not pending.exception() and (prepared := pending.result()) is not None:
                        output.send(("ahead_preview", (upcoming, prepared[3])))
                    pending = None

            if renderer is _render and job["revision"] == 1:
                stage.selection_preview = lambda image: output.send(("selection_preview", image))
            options = {}
            if renderer is _render or getattr(renderer, "func", None) is _render:
                options["preview_callback"] = lambda preview: output.send(("preview", preview))
            result = renderer(job, attempt, stage, **options)
        return "result", result
    except Exception as exc:  # noqa: BLE001 -- process boundary
        message = str(exc) or type(exc).__name__
        if isinstance(exc, OSError) and exc.errno == ENOSPC:
            message = (
                "Temporary storage filled during processing. "
                "Free space on the temporary-session drive, then retry this photo."
            )
        if getattr(sys, "frozen", False):
            print(f"Render failed: {message}", file=sys.stderr, flush=True)
        return "error", message


def _worker(renderer, job, attempt, output):
    with output:
        output.send(_run_attempt(renderer, job, attempt, output))


def _warm_worker(connection):
    # Keep imports warm across successive edits. Only the isolated process
    # changes its working directory or environment for an individual attempt.
    from . import cleanup, quick_render

    if getattr(sys, "frozen", False):
        from . import studio_select
        try:
            studio_select.prime()
        except Exception:
            # Let the verified job report a failure. Manual mask jobs can still run.
            pass
    with connection:
        try:
            connection.send("ready")
        except (BrokenPipeError, EOFError):
            return
        while True:
            try:
                message = connection.recv()
                if message[0] == "prepare":  # arrived after matte completion
                    continue
                renderer, job, attempt = message
            except EOFError:
                return
            terminal = _run_attempt(renderer, job, attempt, connection, warm=True)
            connection.send(terminal)
            if terminal[0] == "error":
                return
            if renderer is _render and sys.platform == "darwin" and not connection.poll(.3):
                from .general_remove import prime
                prime()
            del terminal, renderer, job, attempt


def _stop_process(process):
    if process.is_alive():
        process.terminate()
        process.join(0.5)
        if process.is_alive():
            process.kill()
    process.join()
    process.close()


@dataclass
class _Attempt:
    job: dict
    path: Path
    process: multiprocessing.Process
    output: Connection
    started_at: float
    warm: bool = False
    subject_only: bool = False
    result: dict | None = None
    error: str | None = None


class SessionQueue(QThread):
    """Own review state and the worker queue on one background Qt thread.

    Connect before start(). submit() accepts reducer events and queue commands.
    Close from the GUI thread before destroying the controller.
    """

    # Pass the Python snapshot intact. QVariantMap sorts string keys and
    # review state also uses tuples to identify photo revisions.
    state_changed = Signal(object)
    activity = Signal(dict)
    revision_acknowledged = Signal(str)
    session_error = Signal(str)

    def __init__(self, root: Path, parent=None, *, max_workers=None, renderer=_render, recovered=None):
        super().__init__(parent)
        self.root = Path(root)
        self.max_workers = 1 if max_workers is None else max_workers
        self._allow_overlap = max_workers is None
        self._overlap_retry = None
        self._yield_to_import = False
        self._renderer = renderer
        self._commands = Queue()
        self._context = multiprocessing.get_context("spawn")
        self._running = {}
        self._priority = None
        self._subject_priority = None
        self._paused = False
        self._state = {}
        self._recovered = recovered
        self._storage_wait = None
        self._background_default = None
        self._scratch = None
        self._revisions = None
        self._revision_kinds = {}
        self._standby = None

    def _set_storage_wait(self, message):
        if self._storage_wait != message:
            self._storage_wait = message
            self.activity.emit(
                {"type": "storage_wait", "message": message} if message
                else {"type": "storage_ready"}
            )

    def submit(self, event: dict):
        self._commands.put(event.copy())

    def close(self):
        self.requestInterruption()
        self.wait()

    def _apply(self, event, *, notify=True):
        updated = review.reduce(self._state, event)
        if updated != self._state:
            kind = event["type"]
            if kind in {"complete", "subject_prepared"}:
                result = event["result"]
                photo = result["photo_id"]
                row = updated["photos"][photo]
                if row["result"].get("exportable", True):
                    job = row["job"]
                    try:
                        fields = ("master",) if result.get("deferred_subject") else ("master", "alpha", "diagnostics")
                        for field in fields:
                            artifact = Path(result[field])
                            if artifact.is_symlink() or not artifact.is_file():
                                raise OSError("A rendered artifact is unavailable on the scratch disk")
                        self._revisions.record(
                            photo, job["revision"], self._revision_kinds.get(
                                photo, "manual" if job.get("original_only") or row.get("import_processing")
                                else "analysis",
                            ),
                            {"job": job, "result": row["result"]},
                            enrich_subject=kind == "subject_prepared",
                        )
                    except (OSError, TypeError, ValueError) as exc:
                        error = f"Could not save the completed revision. {exc}"
                        if kind == "subject_prepared":
                            self._fail_subject(job, error)
                        else:
                            self._fail(job, error)
                        return
                    self._revision_kinds.pop(photo, None)
                    row["revision_history"] = self._revisions.availability(photo, checkpoints=True)
                    row["can_reset"] = self._revisions.can_reset(photo)
            elif kind == "restore":
                photo = event["photo_id"]
                updated["photos"][photo]["revision_history"] = self._revisions.availability(
                    photo, checkpoints=True,
                )
                updated["photos"][photo]["can_reset"] = self._revisions.can_reset(photo)
            if kind not in {"initialize", "restore"} and not self._persist_approvals(updated):
                return
            self._state = updated
            if notify:
                self.state_changed.emit(updated)

    def _persist_approvals(self, updated):
        prior = self._state["approvals"]
        approvals = updated["approvals"]
        for key in prior.keys() ^ approvals.keys():
            _, photo, revision = key
            row = updated["photos"][photo]
            method = row["approval_method"] if key in approvals else None
            try:
                self._revisions.set_approval(photo, revision, method)
            except (OSError, ValueError) as exc:
                self.activity.emit({"type": "storage_wait", "message": f"Could not store approval. {exc}"})
                try:
                    # A directory sync failure can happen after the index was replaced.
                    stored = self._revisions.approval_method(photo)
                except (OSError, ValueError):
                    stored = self._state["photos"][photo]["approval_method"]
                if stored == method:
                    continue
                if method is None:
                    # Mark Needs Review affects one photo per event. Keep its
                    # prior row, approval and delivery eligibility together.
                    return False
                approvals.pop(key)
                row.update(status="Needs Review", approval_method=None)
        return True

    def _apply_revision(self, event, prior, *, notify=True):
        photo = event["photo_id"]
        job = prior["job"]
        key = (job["session_id"], photo, job["revision"])
        if (
            key != (event.get("session_id"), photo, event.get("revision"))
            or key in self._state["saving"]
            or (key in self._state["receipts"] and not prior["result"])
            or prior.get("recovery_blocked") or prior.get("rendition_failed")
        ):
            return
        action = (event.get("mask_change") or {}).get("action")
        if event["type"] == "undo" and event.get("mask_history"):
            action = "undo"
        elif event["type"] == "reset":
            action = "reset"
        try:
            if action in {"undo", "redo", "reset"}:
                result = prior.get("result")
                pending = result is None or not result.get("exportable", True)
                if action == "reset":
                    checkpoint = self._revisions.reset(photo, pending=pending)
                else:
                    direction = (0 if pending else -1) if action == "undo" else 1
                    checkpoint = self._revisions.restore(photo, direction)
                if checkpoint:
                    self._apply({**event, "type": "restore", "checkpoint": checkpoint}, notify=notify)
                    self._revision_kinds.pop(photo, None)
                return
            updated = review.reduce(self._state, event)
            current = updated["photos"][photo]
            revision = current["job"]["revision"]
            if revision == job["revision"]:
                return
            history = self._revisions.availability(photo, checkpoints=True)
            has_current = self._revisions.has_current(photo)
            import_command = None
            if event["type"] == "retry":
                if pending := self._revisions.pending_import_command(photo):
                    import_command = pending[0]
                elif review.is_plain_original(current["job"]):
                    import_command = "revert_original"
            self._revisions.advance(photo, revision, import_command=import_command)
            if event["type"] != "retry" or photo not in self._revision_kinds:
                if not has_current:
                    self._revision_kinds[photo] = "manual" if current["job"].get("original_only") else "analysis"
                elif event["type"] == "retry":
                    self._revision_kinds[photo] = "retry"
                elif self._revision_kinds.get(photo) != "analysis":
                    self._revision_kinds[photo] = "manual"
            history["past"] |= has_current
            current["revision_history"] = history
            current["can_reset"] = self._revisions.can_reset(photo, pending=True)
            self._state = updated
            if notify:
                self.state_changed.emit(updated)
        except (OSError, ValueError, TypeError) as exc:
            self.activity.emit({"type": "storage_wait", "message": str(exc)})

    def _fail(self, job, error):
        self._apply({"type": "fail", "failure": {**job, "error": error}})

    def _fail_subject(self, job, error):
        self._apply({**job, "type": "subject_failed", "error": error})

    def _fail_rendition(self, job, error):
        self._apply({
            "type": "fail", "rendition_failed": True,
            "failure": {**job, "error": f"{error}. Select the photo and choose Open in Light Work again from Lightroom Classic."},
        })

    def _import_command(self, event):
        event = {**event, "background_default": self._background_default}
        accepted = {}
        metadata = {}
        for photo_id, revision in review.import_targets(self._state, event).items():
            try:
                history = self._revisions.availability(photo_id, checkpoints=True)
                history["past"] |= self._revisions.has_current(photo_id)
                can_reset = self._revisions.can_reset(photo_id, pending=True)
                self._revisions.advance(photo_id, revision + 1, import_command=event["type"])
            except (OSError, ValueError, TypeError) as exc:
                self.activity.emit({"type": "storage_wait", "message": str(exc)})
                continue
            accepted[photo_id] = revision
            metadata[photo_id] = history, can_reset
        if accepted:
            updated = review.reduce(self._state, {**event, "targets": accepted})
            for photo_id, (history, can_reset) in metadata.items():
                row = updated["photos"][photo_id]
                row.update(revision_history=history, can_reset=can_reset)
                self._revision_kinds[photo_id] = "manual"
            self._state = updated
            if event["type"] == "stop_initial":
                for photo_id in accepted:
                    self._publish_stopped(photo_id, notify=False)
            self.state_changed.emit(self._state)
            for photo_id in accepted:
                if attempt := self._running.pop(photo_id, None):
                    self._discard(attempt)
                    self._finish_attempt(attempt)
        if event.get("acknowledge_revision") and isinstance(event.get("targets"), dict):
            for photo_id in event["targets"]:
                if isinstance(photo_id, str):
                    self.revision_acknowledged.emit(photo_id)

    def _grid_history(self, event):
        prior = self._state
        redo = event["redo"]
        for photo, revision in event["targets"].items():
            row = self._state["photos"].get(photo)
            if not row or row["job"]["revision"] != revision or not row["result"] or row["error"]:
                continue
            self._apply_revision({
                "type": "edit" if redo else "undo",
                "photo_id": photo, "session_id": row["job"]["session_id"], "revision": revision,
                "mask_change": {"action": "redo"} if redo else None, "mask_history": not redo,
            }, row, notify=False)
        if self._state is not prior:
            self.state_changed.emit(self._state)
        for photo in event["targets"]:
            self.revision_acknowledged.emit(photo)

    def _publish_stopped(self, photo_id, *, notify=True):
        row = self._state["photos"][photo_id]
        job = row["job"]
        if (not row.get("stop_import") or not job.get("sha256") or not review.is_plain_original(job)
                or self._renderer is not _render):
            return
        from .worker import _tiff_format

        try:
            _tiff_format(Path(job["input"]))
        except (OSError, ValueError, MemoryError):
            # Malformed input follows the ordinary renderer's failure path.
            return
        self._apply({"type": "complete", "result": review.deferred_original_result(job)}, notify=notify)

    def _prioritize_subject(self, event):
        photo_id = event.get("photo_id")
        if not review.can_prepare_subject(self._state, photo_id):
            return
        job = self._state["photos"][photo_id]["job"]
        if any(event.get(field) != job[field] for field in ("session_id", "revision")):
            return
        self._apply(event)
        self._subject_priority = photo_id

    def _command(self, event):
        kind = event["type"]
        photo_id = event.get("photo_id")
        if kind in ("pause", "resume"):
            self._paused = kind == "pause"
            self.activity.emit({"type": kind})
        elif kind == "prioritize":
            self._priority = photo_id
        elif kind == "workspace_storage":
            self._scratch.set_volumes(
                self.root, ScratchStore.selected_volumes(self.root, event["scratch_volumes"]),
            )
            self._revisions.analysis_checkpoints = event["analysis_checkpoints"]
            self._revisions.manual_undo_limit = event["manual_undo_limit"]
        elif kind in review.IMPORT_COMMANDS:
            self._import_command(event)
        elif kind == "grid_history":
            self._grid_history(event)
        elif kind == "prepare_subject":
            self._prioritize_subject(event)
        elif kind == "cancel":
            row = self._state["photos"].get(photo_id)
            if row and row["status"] == "Pending":
                job = row["job"]
                if any(
                    event.get(key, job[key]) != job[key]
                    for key in ("session_id", "revision")
                ):
                    return
                attempt = self._running.pop(photo_id, None)
                if attempt:
                    self._discard(attempt)
                    self._finish_attempt(attempt)
                self._fail(job, "Processing canceled")
        else:
            prior = self._state["photos"].get(photo_id)
            if kind in ("edit", "undo", "retry", "reset") and prior:
                self._apply_revision(event, prior)
                current = self._state["photos"][photo_id]
                if current["job"]["revision"] != prior["job"]["revision"]:
                    attempt = self._running.pop(photo_id, None)
                    if attempt:
                        self._discard(attempt)
                        self._finish_attempt(attempt)
                    if kind == "retry" or _interactive(current):
                        self._priority = photo_id
            elif kind != "restore":
                self._apply(event)
            if event.get("acknowledge_revision"):
                self.revision_acknowledged.emit(photo_id)

    def _poll_handoff(self, manifest, active):
        done_path = self.root / "done.json"
        done = False
        if done_path.exists():
            if done_path.is_symlink():
                raise ValueError("Expected a private Lightroom completion record")
            record = json.loads(done_path.read_text(encoding="utf-8"))
            done = (
                isinstance(record, dict)
                and record.get("version") == 1
                and record.get("session_id") == manifest["session_id"]
                and record.get("count") == len(manifest["selection"])
            )
            if not done:
                raise ValueError("Invalid Lightroom completion record")
        selection = manifest["selection"]
        if active is not None or self._priority is not None:
            selection = sorted(
                selection,
                key=lambda job: (
                    job["photo_id"] != active,
                    job["photo_id"] != self._priority,
                ),
            )
        for base_job in selection:
            if self.isInterruptionRequested():
                return
            row = self._state["photos"].get(base_job["photo_id"])
            if row is None:
                continue
            job = row["job"]
            if job.get("sha256") or row["error"]:
                continue
            name = f"{job['index']}.json"
            incoming = self.root / "incoming" / name
            ready = self.root / "jobs" / name
            failure = self.root / "failures" / name
            try:
                if incoming.exists() or ready.exists():
                    if not ready.exists():
                        protocol.prepare_job(incoming, expected=base_job)
                    verified = protocol.read_job(ready)
                    if {k: v for k, v in verified.items() if k != "sha256"} != base_job:
                        raise ValueError(
                            "Rendition record does not match its session manifest"
                        )
                    stopped = row.get("stop_import", False)
                    self._apply({"type": "ready", "job": {**job, "sha256": verified["sha256"]}},
                                notify=not stopped)
                    if stopped:
                        self._publish_stopped(job["photo_id"], notify=False)
                        self.state_changed.emit(self._state)
                    return
                elif failure.exists():
                    if failure.is_symlink() or failure.parent.is_symlink():
                        raise ValueError("Expected a private Lightroom failure record")
                    record = json.loads(failure.read_text(encoding="utf-8"))
                    if (
                        not isinstance(record, dict)
                        or any(
                            record.get(field) != base_job[field]
                            for field in (
                                "version",
                                "session_id",
                                "photo_id",
                                "index",
                                "revision",
                            )
                        )
                        or not isinstance(record.get("error"), str)
                        or not record["error"]
                    ):
                        raise ValueError(
                            "Lightroom failure record does not match the manifest"
                        )
                    self._fail_rendition(job, record["error"].rstrip("."))
                    return
                elif done:
                    self._fail_rendition(job, "Lightroom finished without a rendition record")
            except (OSError, ValueError) as exc:
                self._fail_rendition(job, str(exc) or type(exc).__name__)

    def _prime_worker(self):
        if (
            self._renderer is not _render or self._standby is not None
            or any(attempt.warm for attempt in self._running.values())
        ):
            return
        connection, child = self._context.Pipe()
        process = self._context.Process(target=_warm_worker, args=(child,), daemon=True)
        try:
            process.start()
        except (OSError, RuntimeError):
            connection.close()
            process.close()
        else:
            self._standby = process, connection
        finally:
            child.close()

    def _close_standby(self):
        if self._standby is not None:
            process, connection = self._standby
            self._standby = None
            connection.close()
            process.join(0.5)
            _stop_process(process)

    def _take_standby(self, renderer, job, attempt):
        if self._standby is None:
            return None
        process, connection = self._standby
        if not process.is_alive():
            self._close_standby()
            return None
        try:
            connection.send((renderer, job, attempt))
        except (EOFError, OSError, ValueError):
            self._close_standby()
            return None
        self._standby = None
        return process, connection

    def _launch_worker(self, renderer, job, attempt):
        reader, writer = self._context.Pipe(duplex=False)
        process = self._context.Process(
            target=_worker, args=(renderer, job, attempt, writer), daemon=True
        )
        try:
            process.start()
        except Exception:
            reader.close()
            raise
        finally:
            writer.close()
        return process, reader

    def _start_attempt(self, job, storage, *, subject_only=False):
        directory = self._scratch.reserve(job["session_id"], job["photo_id"], storage + _STORAGE_HEADROOM)
        private = directory / str(uuid4())
        try:
            private.mkdir(mode=0o700)
        except OSError:
            self._scratch.release_reservation(directory)
            raise
        attempt = private / "result"
        renderer = self._renderer
        prior = None
        if renderer is _render:
            prior = self._state["photos"][job["photo_id"]].get("last_valid_result")
            if (prior and not prior.get("deferred_subject")
                    and (job.get("repair_edits") or prior.get("repair_base") or prior.get("local_base"))):
                renderer = partial(_render, previous=prior)
        started_at = monotonic()
        try:
            standby = self._take_standby(renderer, job, attempt)
            process, reader = standby or self._launch_worker(renderer, job, attempt)
        except Exception:
            self._scratch.remove_attempt(job["session_id"], job["photo_id"], private.name)
            self._scratch.release_reservation(directory)
            raise
        self._running[job["photo_id"]] = _Attempt(
            job, attempt, process, reader, started_at, warm=bool(standby), subject_only=subject_only,
        )
        if not subject_only:
            self.activity.emit(
                {"type": "start", **job, "pid": process.pid, "attempt": str(attempt),
                 "timestamp": started_at}
            )

    def _finish_attempt(self, attempt):
        finished_at = monotonic()
        if not attempt.subject_only:
            self.activity.emit({"type": "finish", **attempt.job, "timestamp": finished_at})
        return finished_at - attempt.started_at

    def _discard(self, attempt):
        _stop_process(attempt.process)
        attempt.output.close()
        self._scratch.remove_attempt(
            attempt.job["session_id"], attempt.job["photo_id"], attempt.path.parent.name,
        )
        self._scratch.release_reservation(attempt.path.parent.parent)

    def _reap(self):
        for photo_id, attempt in list(self._running.items()):
            finished = not attempt.process.is_alive()
            try:
                while attempt.output.poll():
                    message = attempt.output.recv()
                    if attempt.warm and message == "ready":
                        continue
                    kind, value = message
                    if attempt.subject_only and kind not in {"result", "error"}:
                        continue
                    if kind == "ahead_preview":
                        upcoming, image = value
                        row = self._state["photos"].get(upcoming["photo_id"])
                        if row and row["job"] == upcoming and row["status"] == "Pending" and not row["error"]:
                            self.activity.emit({"type": "selection_preview", **upcoming, "image": image})
                    elif kind == "selection_preview":
                        self.activity.emit({"type": kind, **attempt.job, "image": value})
                    elif kind == "stage":
                        if (value[0] == "decode" and attempt.warm and self.max_workers == 1
                                and not self._paused and attempt.job["revision"] == 1):
                            for other, row in self._state["photos"].items():
                                candidate = row["job"]
                                if (other != photo_id and row["status"] == "Pending"
                                        and not row["error"] and candidate.get("sha256")
                                        and candidate["revision"] == 1 and not candidate.get("foreground_mask")):
                                    attempt.output.send(("prepare", candidate))
                                    break
                        self.activity.emit(
                            {
                                "type": "stage",
                                **attempt.job,
                                "stage": value[0],
                                "seconds": value[1],
                            }
                        )
                    elif kind == "preview":
                        current = self._state["photos"][photo_id]
                        if current["status"] == "Pending" and current["job"]["revision"] == attempt.job["revision"]:
                            self.activity.emit({"type": "local_preview", **attempt.job, **value})
                    elif kind == "result":
                        attempt.result = value
                        if not attempt.warm and value.get("local_base"):
                            self._prime_worker()
                    else:
                        attempt.error = value
            except (EOFError, OSError):
                pass
            if not finished and not (attempt.warm and attempt.result is not None):
                continue
            del self._running[photo_id]
            if attempt.subject_only and self._subject_priority == photo_id:
                self._subject_priority = None
            elapsed = self._finish_attempt(attempt)
            code = attempt.process.exitcode
            if attempt.result is not None and (code == 0 or attempt.warm and code is None):
                if attempt.subject_only:
                    prior = self._state["photos"][photo_id]["result"]
                    if prior and prior.get("deferred_subject"):
                        self._apply({"type": "subject_prepared", "result": {
                            **attempt.result, "master": prior["master"],
                            "approved_master_sha256": prior["approved_master_sha256"],
                            "warnings": prior["warnings"],
                        }})
                    accepted = self._state["photos"][photo_id]["result"]
                    owns_result = bool(accepted and accepted.get("alpha")
                                       and accepted["alpha"] == attempt.result.get("alpha"))
                else:
                    self._apply({
                        "type": "complete",
                        "result": {**attempt.result, "processing_seconds": elapsed},
                    })
                    owns_result = self._state["photos"][photo_id]["result"] is not None
                if owns_result:
                    reusable = attempt.warm and self._standby is None
                    if reusable:
                        self._standby = attempt.process, attempt.output
                    else:
                        attempt.output.close()
                        _stop_process(attempt.process)
                        if attempt.warm:
                            self._prime_worker()
                    self._scratch.release_reservation(attempt.path.parent.parent)
                    continue
            self._discard(attempt)
            if attempt.warm:
                self._prime_worker()
            error = attempt.error or f"Worker exited ({code}) without a verified result"
            if attempt.subject_only:
                self._fail_subject(attempt.job, error)
            else:
                self._fail(attempt.job, error)

    def _schedule(self, active):
        rows = self._state["photos"]
        ready = [
            row["job"]
            for photo, row in rows.items()
            if photo not in self._running
            and row["status"] == "Pending"
            and row["error"] is None
            and row["job"].get("sha256")
        ]
        if self._paused:
            # Stopping or reverting may prepare the original while automatic work stays paused.
            ready = [job for job in ready if review.is_plain_original(job)]
        else:
            if active is not None:
                ready = [job for job in ready if job["photo_id"] == active
                         or _interactive(rows[job["photo_id"]])]
            ready = dispatch(ready, {"type": "prioritize", "photo_id": self._priority})
        subjects = [
            (row["job"], True) for photo, row in rows.items()
            if photo not in self._running and not row.get("subject_error")
            and review.can_prepare_subject(self._state, photo)
            and (not self._paused or photo == self._subject_priority)
        ]
        # Preparing coverage never holds up ordinary queue work. An open
        # Retouch image is the exception and can request its subject first.
        first = [entry for entry in subjects if entry[0]["photo_id"] == self._subject_priority]
        edits = [(job, False) for job in ready if _interactive(rows[job["photo_id"]])]
        ordinary = [(job, False) for job in ready if not _interactive(rows[job["photo_id"]])]
        foreground = edits + first
        if self._allow_overlap and self._yield_to_import and not self._running and ordinary:
            waiting = ordinary + foreground
        else:
            waiting = foreground + ordinary
        waiting += [entry for entry in subjects if entry not in first]
        if not waiting:
            self._set_storage_wait(None)
            return

        from studio_backdrop.cli import safe_workers

        limit = 1
        if not self._allow_overlap:
            inputs = [job["input"] for job, _ in waiting]
            inputs.extend(attempt.job["input"] for attempt in self._running.values())
            limit = safe_workers(inputs, self.max_workers, "birefnet")
        if (first or ready) and len(self._running) >= limit:
            for photo, attempt in self._running.items():
                if attempt.subject_only and photo != self._subject_priority:
                    del self._running[photo]
                    self._discard(attempt)
                    break
        if self._allow_overlap and len(self._running) == 1:
            running = next(iter(self._running.values()))
            running_edit = running.subject_only or _interactive(rows[running.job["photo_id"]])
            candidates = ordinary if running_edit else foreground
            if not candidates or not self._can_start_second(running, candidates[0], running_edit):
                return
            waiting = candidates
            limit = 2
        for job, subject_only in waiting[: max(0, limit - len(self._running))]:
            storage = _attempt_storage(job)
            try:
                self._start_attempt(job, storage, subject_only=subject_only)
            except ScratchUnavailable as exc:
                if not subject_only:
                    self._set_storage_wait(str(exc))
                break
            except (OSError, RuntimeError, ValueError) as exc:
                if subject_only:
                    self._fail_subject(job, str(exc) or type(exc).__name__)
                else:
                    self._fail(job, str(exc) or type(exc).__name__)
            else:
                self._set_storage_wait(None)
                self._yield_to_import = len(self._running) == 1 and (job, subject_only) in foreground
            if self._priority == job["photo_id"]:
                self._priority = None

    def _can_start_second(self, running, candidate, running_edit):
        job, subject_only = candidate
        key = (running.path, job["photo_id"], job["revision"])
        now = monotonic()
        if self._overlap_retry and self._overlap_retry[0] == key and now < self._overlap_retry[1]:
            return False
        self._overlap_retry = (key, now + 1)
        background, foreground = (job, running.job) if running_edit else (running.job, job)
        subject = running.subject_only if running_edit else subject_only
        prior = None if subject else self._state["photos"][foreground["photo_id"]].get("last_valid_result")
        return _can_overlap(background, foreground, prior,
                            import_pid=None if running_edit else running.process.pid)

    def _apply_commands(self):
        while True:
            try:
                event = self._commands.get_nowait()
            except Empty:
                return
            self._command(event)

    def run(self):
        try:
            manifest = load_manifest(self.root)
            self._background_default = manifest.get("background_default")
            self.root = self.root.resolve(strict=True)
            settings = Preferences().load()
            self._scratch = ScratchStore.from_settings(self.root, settings)
            self._revisions = RevisionStore(
                self.root, analysis_checkpoints=settings.analysis_checkpoints,
                manual_undo_limit=settings.manual_undo_limit, scratch=self._scratch,
            )
            active = manifest["selection"][manifest["active_index"]]["photo_id"]
            jobs = [initial_render_job(manifest, job) for job in manifest["selection"]]
            if self._recovered is not None:
                jobs = [row["job"] for row in self._recovered]
                if not any(job["photo_id"] == active for job in jobs):
                    active = None
            self._apply({
                "type": "initialize", "jobs": jobs, "recovered": self._recovered or (),
            })
            for photo_id in self._state["photos"]:
                self._publish_stopped(photo_id)
            self._prime_worker()
            while not self.isInterruptionRequested():
                self._apply_commands()
                if self._recovered is None or any(
                    row["job"].get("original_only") and not row["job"].get("sha256") and not row["error"]
                    for row in self._state["photos"].values()
                ):
                    self._poll_handoff(manifest, active)
                self._apply_commands()
                self._reap()
                if self.isInterruptionRequested():
                    break
                if active is not None:
                    row = self._state["photos"][active]
                    if (active in self._running or row["error"] or row["status"] != "Pending"
                            or row["job"].get("original_only")):
                        active = None
                self._schedule(active)
                self.msleep(20)
        except (OSError, TypeError, ValueError) as exc:
            self.session_error.emit(str(exc) or type(exc).__name__)
        finally:
            self._close_standby()
            for attempt in self._running.values():
                self._discard(attempt)
                self._finish_attempt(attempt)
            self._running.clear()
