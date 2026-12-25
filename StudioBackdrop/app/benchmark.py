"""Record interaction measurements and exercise batch delivery with a fake catalog."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import tifffile

from . import approval, composition, delivery, protocol, recovery, review, scheduler
from .history import RevisionStore


class InteractionProbe:
    """Record event-to-paint samples and report nearest-rank percentiles."""

    def __init__(self):
        self.samples = {name: [] for name in (
            "stroke", "warm_undo_redo", "cold_restore", "local_preview",
        )}

    def painted(self, interaction, started, finished):
        self.samples[interaction].append(round((finished - started) * 1000, 3))

    def report(self, inference_calls):
        return {
            "latency_ms": {name: list(samples) for name, samples in self.samples.items()},
            "p95_ms": {
                name: sorted(samples)[(95 * len(samples) + 99) // 100 - 1] if samples else None
                for name, samples in self.samples.items()
            },
            "inference_calls": dict(inference_calls),
        }


def _write(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")


def _jobs(root, originals, count):
    jobs = []
    for index in range(count):
        source = originals / f"photo-{index:03d}.raw"
        source.write_bytes(f"original {index}".encode())
        path = root / "input" / f"{index}.tif"
        _image(path, index)
        job = {
            "version": 1, "session_id": root.name, "catalog_id": str(originals / "Fake.lrcat"),
            "photo_id": str(index + 1), "copy_id": "original", "index": index,
            "source": str(source), "input": str(path), "revision": 1,
        }
        jobs.append(job)
        _write(root / "incoming" / f"{index}.json", job)
    _write(root / "session.json", {
        "version": 1, "session_id": root.name, "catalog_id": jobs[0]["catalog_id"],
        "active_index": 0, "selection": jobs,
    })
    return jobs


def _image(path, index, revision=0):
    pixels = np.zeros((4, 5, 3), dtype=np.uint16)
    pixels[:, :, :2] = (index % 65536, revision)
    tifffile.imwrite(path, pixels, photometric="rgb")


def _result(root, job, exportable=True):
    folder = root / "attempts" / f"{job['index']}-{job['revision']}"
    folder.mkdir()
    master = folder / "master.tif"
    alpha = folder / "alpha.tif"
    diagnostics = folder / "metrics.json"
    _image(master, job["index"], job["revision"])
    tifffile.imwrite(alpha, np.zeros((4, 5), dtype=np.uint16))
    _write(diagnostics, {})
    return {
        **job, "master": str(master), "alpha": str(alpha), "diagnostics": str(diagnostics),
        "exportable": exportable, "warnings": [] if exportable else ["Fixture needs repair"],
        "timings": {},
    }


def _identity(record):
    return record["session_id"], record["photo_id"], record["revision"]


class _Catalog:
    """Keep catalog state across simulated listener restarts."""

    def __init__(self):
        self.paths = set()
        self.insertions = Counter()

    def receive(self, root, request):
        final = Path(request["final_path"])
        with tifffile.TiffFile(final) as image:
            pixels = image.asarray()
            if tuple(pixels[0, 0, :2]) != (request["index"] % 65536, request["revision"]):
                raise AssertionError("Imported file does not match its fixture photo and revision")
        if final not in self.paths:
            self.paths.add(final)
            self.insertions[_identity(request)] += 1
        receipt = {**request, "ok": True}
        _write(root / "import_receipts" / f"{request['request_id']}.json", receipt)
        return delivery.read_receipt(root, request)


def _exercise(root, originals, count):
    for name in ("input", "incoming", "attempts"):
        (root / name).mkdir()
    jobs = _jobs(root, originals, count)
    queue = scheduler.SessionQueue(root)
    queue._revisions = RevisionStore(root)
    queue._apply({"type": "initialize", "jobs": scheduler.load_manifest(root)["selection"]})
    for base in jobs:
        file = root / "incoming" / f"{base['index']}.json"
        pinned = protocol.read_job(protocol.prepare_job(file, expected=base))
        queue._apply({"type": "ready", "job": pinned})

    injected = Counter()
    expected = set()
    auto_approval_candidates = 0
    first_review = None
    start = perf_counter()
    ready = [row["job"] for row in queue._state["photos"].values()]
    priority = jobs[-1]["photo_id"]
    ready = scheduler.dispatch(ready, {"type": "prioritize", "photo_id": priority})
    if ready[0]["photo_id"] == priority and count > 1:
        injected["prioritized"] += 1

    for pinned in ready:
        photo_id = pinned["photo_id"]
        case = pinned["index"] % 15
        if case in (0, 1):
            if case == 0:
                queue._command({"type": "cancel", **pinned})
                injected["canceled"] += 1
            else:
                queue._apply({"type": "fail", "failure": {**pinned, "error": "Injected error"}})
                injected["failed"] += 1
            if not queue._state["photos"][photo_id]["error"]:
                raise AssertionError("An interrupted fixture did not enter a retryable state")
            queue._command({"type": "retry", **pinned})
            injected["retried"] += 1
        elif case == 2:
            previous = _result(root, pinned)
            update = composition.replay(pinned, {"frame_settings": {"left": 4}})
            queue._command({"type": "edit", **update})
            queue._apply({"type": "complete", "result": previous})
            if queue._state["photos"][photo_id]["result"] is None:
                injected["stale_completions"] += 1
            injected["edited"] += 1
        elif case == 3:
            queue._command({"type": "mark_needs_review", **pinned})
        elif case == 5:
            continue

        job = queue._state["photos"][photo_id]["job"]
        result = _result(root, job, exportable=case != 4)
        queue._apply({"type": "complete", "result": result})
        if first_review is None and queue._state["photos"][photo_id]["status"] == "Needs Review":
            first_review = perf_counter() - start
        auto_approval_candidates += approval.eligible(result, {
            "current_revision": job["revision"], "opt_in": True,
            "calibrations": approval.CALIBRATIONS,
        })
        if case not in (3, 4, 6):
            # Derive the expected receipt ledger from injected events, without inspecting approvals.
            expected.add((root.name, photo_id, 2 if case in (0, 1, 2) else 1))

    state = queue._state
    selected = [job["photo_id"] for job in jobs if job["index"] % 15 not in (3, 6)]
    state = review.reduce(state, {
        "type": "prepare_approval", "approval_keys": review.approval_keys(state, selected),
    })
    state = review.reduce(state, {
        "type": "confirm_approval", "request_id": state["approval_batch"]["request_id"],
        "accept_warnings": True,
    })
    injected["bulk_approvals"] += 1
    state = review.reduce(state, {"type": "save_reviewed", "attempt_id": "first"})
    snapshots = list(state["saving"].values())
    catalog = _Catalog()
    deferred = None
    duplicate_requests = []
    for position, approved in enumerate(snapshots):
        if position == 0 and len(snapshots) > 1:
            state = review.reduce(state, {
                **approved, "type": "save_failed", "attempt_id": "first",
                "error": "Injected pre-publication failure",
            })
            injected["save_failures"] += 1
            continue
        final = delivery.publish(approved, Path(approved["master"]))
        request = delivery.request_import(root, approved, final)
        duplicate_requests.append((approved, request))
        if position == 1:
            # Lose the incoming response at this restart boundary.
            deferred = request
            continue
        receipt = catalog.receive(root, request)
        state = review.reduce(state, {
            "type": "receipt", "receipt": {**receipt, "attempt_id": "first"},
        })

    state = review.reduce(state, {"type": "save_reviewed", "attempt_id": "retry"})
    for key in state["save_batch"]:
        approved = state["saving"][key]
        final = delivery.publish(approved, Path(approved["master"]))
        request = delivery.request_import(root, approved, final)
        duplicate_requests.append((approved, request))
        receipt = catalog.receive(root, request)
        state = review.reduce(state, {
            "type": "receipt", "receipt": {**receipt, "attempt_id": "retry"},
        })

    rows = recovery.recover(root, jobs[0]["catalog_id"])
    recovered = review.reduce({}, {
        "type": "initialize", "jobs": [row["job"] for row in rows], "recovered": rows,
    })
    for row in rows:
        if row["status"] == "pending_import":
            job = row["job"]
            request = delivery.request_import(root, job, row["final"])
            receipt = catalog.receive(root, request)
            attempt = recovered["save_attempts"][_identity(job)]
            recovered = review.reduce(recovered, {
                "type": "receipt", "receipt": {**receipt, "attempt_id": attempt},
            })
            injected["recovered_imports"] += 1

    if deferred:
        catalog.receive(root, deferred)
    for approved, request in duplicate_requests:
        old = catalog.receive(root, request)
        final = delivery.publish(approved, Path(approved["master"]))
        replayed = delivery.request_import(root, approved, final)
        receipt = catalog.receive(root, replayed)
        for delayed in (old, receipt):
            recovered = review.reduce(recovered, {
                "type": "receipt", "receipt": {**delayed, "attempt_id": "first"},
            })
        injected["duplicate_replays"] += 1

    final_rows = recovery.recover(root, jobs[0]["catalog_id"])
    observed = {_identity(row["receipt"]) for row in final_rows if row["status"] == "saved"}
    if observed != set(recovered["receipts"]) or observed != set(catalog.insertions):
        raise AssertionError("Review, recovery and mock catalog disagree")
    if any(row["status"] not in ("ready", "saved") for row in final_rows):
        raise AssertionError("Unexpected unsettled delivery after recovery")
    if any(Path(job["source"]).read_bytes() != f"original {job['index']}".encode() for job in jobs):
        raise AssertionError("Fixture original was modified")
    files = set(originals.glob("*-Edit*.tif"))
    if files != catalog.paths:
        raise AssertionError("Published files do not match catalog paths")

    expected_revisions = {key[:2]: key[2] for key in expected}
    return {
        "total": len(jobs), "exported": sorted(observed), "eligible_snapshot_ids": sorted(expected),
        "duplicate_count": sum(number - 1 for number in catalog.insertions.values()),
        "stale_count": sum(key[:2] in expected_revisions and key[2] != expected_revisions[key[:2]]
                           for key in observed),
        "unapproved_count": sum(key[:2] not in expected_revisions for key in observed),
        "injected": dict(injected), "automatic_candidates": auto_approval_candidates,
        "synthetic_first_review_seconds": first_review, "workflow_seconds": perf_counter() - start,
    }


def exercise(root: Path, count: int) -> dict:
    """Run a deterministic, isolated workflow for count generated jobs under root."""
    if type(count) is not int or count < 1:
        raise ValueError("Expected a positive fixture count")
    with TemporaryDirectory(prefix="batch-", dir=Path(root).resolve(strict=True)) as name:
        workspace = Path(name)
        session = workspace / str(uuid4())
        originals = workspace / "originals"
        session.mkdir()
        originals.mkdir()
        return _exercise(session, originals, count)
