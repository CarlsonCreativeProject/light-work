import pytest

from StudioBackdrop.app.review import approval_keys, reduce


def _job(photo_id, index=0, **overrides):
    return {
        "version": 1,
        "session_id": "session-1",
        "catalog_id": "/catalog.lrcat",
        "photo_id": photo_id,
        "copy_id": photo_id if photo_id == "B" else "original",
        "source": "/original.nef",
        "input": f"/session/input/{index}.tif",
        "index": index,
        "revision": 1,
        "sha256": "a" * 64,
        **overrides,
    }


def _result(job, **overrides):
    return {
        **job,
        "master": f"/attempts/{job['photo_id']}/{job['revision']}/master.tif",
        "alpha": "/attempt/alpha.tif",
        "diagnostics": "/attempt/metrics.json",
        "warnings": [],
        "timings": {},
        **overrides,
    }


def _event(kind, job, **fields):
    return {
        "type": kind,
        **{key: job[key] for key in ("session_id", "photo_id", "revision")},
        **fields,
    }


def test_late_result():
    a, b, c = _job("A"), _job("B", 1), _job("C", 2)
    state = reduce({}, {"type": "initialize", "jobs": [a, b, c]})
    state = reduce(state, {"type": "complete", "result": _result(a)})
    state = reduce(state, _event("approve", a))
    assert state["photos"]["A"]["status"] == "Reviewed"

    state = reduce(state, _event("edit", a))
    state = reduce(state, {"type": "complete", "result": _result(a)})
    state = reduce(state, {"type": "prepare_approval", "approval_keys": approval_keys(state)})
    request = state["approval_batch"]["request_id"]
    state = reduce(state, {"type": "complete", "result": _result(b)})
    state = reduce(state, {"type": "confirm_approval", "request_id": request})
    failure = _event("fail", c, index=2, version=1, error="Original is missing")
    state = reduce(state, {"type": "fail", "failure": failure})
    state = reduce(state, {"type": "save_reviewed"})

    states = [photo["status"] for photo in state["photos"].values()]
    save_ids = [record["photo_id"] for record in state["save_batch"].values()]
    retryable = {
        photo_id for photo_id, photo in state["photos"].items() if photo["error"]
    }
    assert states == ["Pending", "Needs Review", "Pending"] and save_ids == []
    assert retryable == {"C"}


def test_bulk_approval_requires_warning_confirmation_for_frozen_revisions():
    a, b, c = _job("A"), _job("B", 1), _job("C", 2)
    state = reduce({}, {"type": "initialize", "jobs": [a, b, c]})
    for job in (a, b, c):
        state = reduce(
            state,
            {"type": "complete", "result": _result(job, warnings=["Mask uncertain"])},
        )
    state = reduce(
        state,
        {"type": "prepare_approval", "approval_keys": approval_keys(state, ["A", "B"])},
    )
    batch = state["approval_batch"]
    assert batch["warnings"] == {
        ("session-1", "A", 1): ["Mask uncertain"],
        ("session-1", "B", 1): ["Mask uncertain"],
    }
    confirm = {"type": "confirm_approval", "request_id": batch["request_id"]}
    assert reduce(state, confirm) == state
    state = reduce(state, _event("undo", b))
    state = reduce(state, {"type": "complete", "result": _result({**b, "revision": 2})})
    state = reduce(state, {**confirm, "accept_warnings": True})
    assert [row["status"] for row in state["photos"].values()] == [
        "Reviewed",
        "Needs Review",
        "Needs Review",
    ]


def test_save_snapshots_lock_revisions_until_matching_receipt():
    a, b = _job("A"), _job("B", 1)
    state = reduce({}, {"type": "initialize", "jobs": [a, b]})
    result = _result(a)
    state = reduce(state, {"type": "complete", "result": result})
    state = reduce(state, _event("approve", a))
    key = ("session-1", "A", 1)
    result["master"] = "changed-by-caller"
    state = reduce(state, {"type": "save_reviewed"})
    assert state["save_batch"][key]["master"] == "/attempts/A/1/master.tif"
    assert reduce(state, _event("undo", a)) == state
    assert reduce(state, _event("mark_needs_review", a)) == state
    assert (
        reduce(
            state,
            {
                "type": "receipt",
                "receipt": {**a, "revision": 2, "final_path": "/wrong.tif"},
            },
        )
        == state
    )

    state = reduce(state, {"type": "complete", "result": _result(b)})
    state = reduce(state, _event("approve", b))
    state = reduce(state, {"type": "save_reviewed"})
    assert list(state["save_batch"]) == [("session-1", "B", 1)]
    receipt = _event("receipt", a, final_path="/original-Edit.tif")
    state = reduce(state, {"type": "receipt", "receipt": receipt})
    assert state["receipts"][key]["final_path"] == "/original-Edit.tif"
    assert state["photos"]["A"]["status"] == "Reviewed"
    state = reduce(state, {"type": "save_reviewed"})
    assert not state["save_batch"]
    state = reduce(state, _event("undo", a))
    assert state["photos"]["A"]["job"]["revision"] == 2
    assert state["photos"]["A"]["status"] == "Pending"
    assert state["receipts"][key]["final_path"] == "/original-Edit.tif"


def test_overwrite_requires_exact_prior_receipt_for_the_same_photo():
    a, b = _job("A"), _job("B", 1)
    state = reduce({}, {"type": "initialize", "jobs": [a, b]})
    for job in (a, b):
        state = reduce(state, {"type": "complete", "result": _result(job)})
        state = reduce(state, _event("approve", job))
    state = reduce(state, {"type": "save_reviewed"})
    for job in (a, b):
        state = reduce(state, {"type": "receipt", "receipt": {**job, "final_path": f"/{job['photo_id']}.tif"}})
    first = ("session-1", "A", 1)
    prior = state["receipts"][first]
    state = reduce(state, _event("edit", a, surface_settings={"wall_smoothing": .2}))
    assert first not in state["approvals"] and state["receipts"][first] == prior
    assert state["photos"]["A"]["status"] == "Pending"
    revised = state["photos"]["A"]["job"]
    state = reduce(state, {"type": "complete", "result": _result(revised)})
    state = reduce(state, _event("approve", revised))
    key = ("session-1", "A", 2)
    for invalid in (state["receipts"][("session-1", "B", 1)], {**prior, "final_path": "/wrong.tif"}):
        rejected = reduce(state, {"type": "save_reviewed", "overwrite_receipts": {key: invalid}})
        assert not rejected["saving"] and not rejected["save_batch"]
    saved = reduce(state, {"type": "save_reviewed", "overwrite_receipts": {key: prior}})
    assert saved["saving"][key]["overwrite_receipt"] == prior
    assert "overwrite_receipt" not in saved["approvals"][key]
    assert reduce(saved, _event("edit", revised)) == saved


def test_completion_requires_current_pinned_identity_and_retry_advances_revision():
    job = _job("A")
    manifest_job = {key: value for key, value in job.items() if key != "sha256"}
    state = reduce({}, {"type": "initialize", "jobs": [manifest_job]})
    result = _result(job)
    assert reduce(state, {"type": "complete", "result": result}) == state
    state = reduce(state, {"type": "ready", "job": job})
    for identity, wrong_value in [
        ("catalog_id", "/other.lrcat"),
        ("copy_id", "virtual-copy"),
        ("index", 1),
        ("source", "/different.nef"),
        ("input", "/different.tif"),
        ("sha256", "b" * 64),
        ("revision", True),
    ]:
        assert (
            reduce(
                state, {"type": "complete", "result": {**result, identity: wrong_value}}
            )
            == state
        )
    failure = _event("fail", job, index=0, error="Engine failed")
    state = reduce(state, {"type": "fail", "failure": failure})
    assert reduce(state, {"type": "complete", "result": result}) == state
    state = reduce(state, _event("retry", job))
    assert reduce(state, {"type": "complete", "result": result}) == state
    state = reduce(
        state, {"type": "complete", "result": _result({**job, "revision": 2})}
    )
    current = state["photos"]["A"]
    assert current["status"] == "Needs Review"
    assert current["error"] is None
    assert current["result"]["revision"] == 2


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("edit", {"quality": "Maximum", "batch_default": True}),
        ("edit", {"quality": "Maximum"}),
        ("undo", {}),
    ],
)
def test_stale_revision_event_does_not_restart_failed_photo(kind, fields):
    job = _job("A")
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    stale_event = _event(kind, state["photos"]["A"]["job"], **fields)
    failure = _event("fail", job, index=0, error="Engine failed")
    state = reduce(state, {"type": "fail", "failure": failure})
    assert reduce(state, stale_event) == state


def test_definite_publication_failure_allows_retry_and_mark_for_review():
    job = _job("A")
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": _result(job)})
    state = reduce(state, _event("approve", job))
    state = reduce(state, {"type": "save_reviewed"})
    state = reduce(state, _event("save_failed", job, error="Unwritable folder"))
    assert state["save_errors"][("session-1", "A", 1)] == "Unwritable folder"
    state = reduce(state, {"type": "save_reviewed"})
    assert list(state["save_batch"]) == [("session-1", "A", 1)]
    state = reduce(state, _event("save_failed", job, error="Unwritable folder"))
    state = reduce(state, _event("mark_needs_review", job))
    state = reduce(state, {"type": "save_reviewed"})
    assert state["photos"]["A"]["status"] == "Needs Review"
    assert not state["save_batch"]


def test_incomplete_worker_record_cannot_be_approved_or_saved():
    job = _job("A")
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": job})
    state = reduce(state, _event("approve", job))
    state = reduce(state, {"type": "save_reviewed"})
    assert state["photos"]["A"]["status"] == "Pending"
    assert not state["save_batch"]


def test_bulk_confirmation_is_bound_to_the_request_and_can_be_canceled():
    job = _job("A")
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": _result(job)})
    state = reduce(state, {"type": "prepare_approval", "approval_keys": approval_keys(state)})
    first = state["approval_batch"]["request_id"]
    state = reduce(state, {"type": "prepare_approval", "approval_keys": approval_keys(state)})
    second = state["approval_batch"]["request_id"]
    assert reduce(state, {"type": "confirm_approval", "request_id": first}) == state
    state = reduce(state, {"type": "cancel_approval", "request_id": second})
    state = reduce(state, {"type": "confirm_approval", "request_id": second})
    assert state["photos"]["A"]["status"] == "Needs Review"


def test_batch_preparation_rejects_new_revision_and_late_completion():
    a, b, c = _job("A"), _job("B", 1), _job("C", 2)
    state = reduce({}, {"type": "initialize", "jobs": [a, b, c]})
    for job in (a, b):
        state = reduce(state, {"type": "complete", "result": _result(job)})
    keys = approval_keys(state)
    assert keys == (("session-1", "A", 1), ("session-1", "B", 1))

    state = reduce(state, _event("edit", b))
    state = reduce(state, {"type": "complete", "result": _result({**b, "revision": 2})})
    state = reduce(state, {"type": "complete", "result": _result(c)})
    state = reduce(state, {"type": "prepare_approval", "approval_keys": keys})
    batch = state["approval_batch"]
    assert batch["keys"] == (("session-1", "A", 1),)
    state = reduce(
        state, {"type": "confirm_approval", "request_id": batch["request_id"]}
    )
    assert [key[1] for key in state["approvals"]] == ["A"]


def test_unapprove_group_respects_saved_saving_and_stale_revisions():
    jobs = [_job(name, i) for i, name in enumerate("ABCD")]
    state = reduce({}, {"type": "initialize", "jobs": jobs})
    for job in jobs:
        state = reduce(state, {"type": "complete", "result": _result(job)})
        state = reduce(state, _event("approve", job))
    keys = list(state["approvals"])
    snapshot = {key: state["approvals"][key] for key in keys[:2]}
    state = reduce(state, {"type": "save_reviewed", "snapshot": snapshot})
    state = reduce(state, {"type": "receipt", "receipt": {**jobs[0], "final_path": "/a.tif"}})
    assert keys[0] in state["receipts"] and keys[1] in state["saving"]
    keys[2] = ("session-1", "C", 99)
    updated = reduce(state, {"type": "unapprove", "approval_keys": keys})
    assert [row["status"] for row in updated["photos"].values()] == [
        "Reviewed", "Reviewed", "Reviewed", "Needs Review",
    ]
    assert updated["receipts"] == state["receipts"]
    assert updated["saving"] == state["saving"]
