from copy import deepcopy
from pathlib import Path

from PySide6.QtWidgets import QCheckBox

from StudioBackdrop.app import approval, delivery, protocol, recovery, review
from StudioBackdrop.tests.test_review import _event, _job, _result
from StudioBackdrop.tests.test_scheduler import publish, session
from StudioBackdrop.tests.test_window import open_review, render_review_fixture


def _clean(job, **overrides):
    result = _result(
        job,
        exportable=True,
        analysis={
            "build": "fixture-release",
            "platform": "darwin-arm64",
            "quality": "Balanced",
            "device": "cpu",
            "models": {"U2Net": "a" * 64},
            "checks_complete": True,
            "required_checks": dict.fromkeys(
                ("subject_matte", "paper_support", "local_crossing", "sweep_transition"), True
            ),
            "issues": [],
            "fallbacks": [],
        },
    )
    return {**result, **overrides}


def _calibration(result):
    return {
        "configuration": {
            key: result["analysis"][key]
            for key in ("build", "platform", "quality", "device", "models")
        },
        "human_approved": True,
        "unseen_shoots": ["fixture-shoot-A", "fixture-shoot-B"],
        "minimum_samples": 80,
        "maximum_false_approval_rate": 0.015,
        "sample_count": 100,
        "approved_count": 80,
        "false_approvals": 1,
        "critical_misses": [],
    }


def test_hold():
    job = _job("A")
    result = _clean(job)
    calibration = _calibration(result)
    policy = {
        "opt_in": True, "current_revision": 1, "calibrations": [calibration],
    }
    incomplete = deepcopy(result)
    incomplete["analysis"]["required_checks"].pop("sweep_transition")
    fallback = deepcopy(result)
    fallback["analysis"]["fallbacks"].append("base model")
    unvalidated = deepcopy(result)
    unvalidated["analysis"]["build"] = "unvalidated-build"
    miss = {**calibration, "critical_misses": ["contact loss"]}
    decisions = [
        approval.eligible(result, policy),
        approval.eligible(result, {**policy, "opt_in": False}),
        approval.eligible(incomplete, policy),
        approval.eligible(result, {**policy, "current_revision": 2}),
        approval.eligible(fallback, policy),
        approval.eligible(result, {**policy, "manual_hold": True}),
        approval.eligible(unvalidated, policy),
        approval.eligible(result, {**policy, "calibrations": [miss]}),
    ]
    assert decisions == [True, False, False, False, False, False, False, False]


def test_unresolved_warned_edited_or_unqualified_results_require_review():
    result = _clean(_job("A"))
    calibrated = _calibration(result)
    policy = {"opt_in": True, "current_revision": 1, "calibrations": [calibrated]}
    for result_change in (
        {"warnings": ["Inspect the shoe"]},
        {"exportable": False},
        {"analysis": {**result["analysis"], "issues": [{"checked": True}]}},
        {"analysis": {**result["analysis"], "quality": "Fast"}},
        {"analysis": {**result["analysis"], "device": "mps"}},
        {"analysis": {**result["analysis"], "platform": "win32-amd64"}},
        {"analysis": {**result["analysis"], "models": {"U2Net": "b" * 64}}},
    ):
        assert not approval.eligible({**result, **result_change}, policy)
    assert not approval.eligible(result, {**policy, "edited": True})
    for changed in (
        {"human_approved": False},
        {"minimum_samples": 101},
        {"maximum_false_approval_rate": 0.01},
        {"unseen_shoots": []},
    ):
        assert not approval.eligible(
            result, {**policy, "calibrations": [{**calibrated, **changed}]}
        )
    for critical in ("subject damage", "contact loss", "studio exterior", "reconstruction seam"):
        blocked = {**calibrated, "critical_misses": [critical]}
        assert not approval.eligible(result, {**policy, "calibrations": [calibrated, blocked]})


def test_reducer_approves_only_clean_current_arrivals_and_leaves_save_explicit(monkeypatch):
    a, b, c, d = (_job(photo, index) for index, photo in enumerate("ABCD"))
    calibrated = _calibration(_clean(a))
    monkeypatch.setattr(approval, "CALIBRATIONS", (calibrated,))
    monkeypatch.setattr(approval, "runtime_identity", lambda: {
        "build": "fixture-release", "platform": "darwin-arm64",
    })
    state = review.reduce({}, {"type": "initialize", "jobs": [a, b, c, d]})
    state = review.reduce(state, {"type": "complete", "result": _clean(a)})
    state = review.reduce(state, {"type": "set_intelligent_approval", "enabled": True})
    state = review.reduce(state, _event("mark_needs_review", b))
    state = review.reduce(state, _event("edit", c))
    assert review.reduce(state, {"type": "complete", "result": _clean(c)}) == state
    for result in (_clean(b), _clean({**c, "revision": 2}), _clean(d)):
        state = review.reduce(state, {"type": "complete", "result": result})

    assert [row["status"] for row in state["photos"].values()] == [
        "Needs Review", "Needs Review", "Needs Review", "Reviewed",
    ]
    assert state["photos"]["D"]["approval_method"] == "automatic"
    assert list(review.save_snapshot(state)) == [("session-1", "D", 1)]
    assert not state["save_batch"] and not state["saving"]

    edited = review.reduce(state, _event("edit", d))
    assert not review.save_snapshot(edited)
    edited = review.reduce(edited, {"type": "complete", "result": _clean({**d, "revision": 2})})
    assert edited["photos"]["D"]["status"] == "Needs Review"

    state = review.reduce(state, _event("mark_needs_review", d))
    assert not review.save_snapshot(state)
    state = review.reduce(state, _event("approve", d))
    assert state["photos"]["D"]["approval_method"] == "manual"


def test_preferences_offer_manual_approval_controls_only(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.shortcut_help.trigger()
    assert not any(control.text() == "Intelligent approval"
                   for control in view.shortcut_dialog.findChildren(QCheckBox))
    assert not view.state["intelligent_approval"] and not view.state["approvals"]


def _render_calibrated_fixture(job, attempt, stage_callback):
    return {
        **render_review_fixture(job, attempt, stage_callback),
        "analysis": _clean(job)["analysis"], "exportable": True, "warnings": [],
    }


def test_opt_in_routes_later_results_to_reviewed_without_delivery(tmp_path, qtbot, monkeypatch):
    configuration = _calibration(_clean(_job("A")))
    monkeypatch.setattr(approval, "CALIBRATIONS", (configuration,))
    monkeypatch.setattr(approval, "runtime_identity", lambda: {
        "build": "fixture-release", "platform": "darwin-arm64",
    })
    view = open_review(tmp_path, qtbot, monkeypatch, _render_calibrated_fixture, held_photo="C")
    view.controller.submit({"type": "set_intelligent_approval", "enabled": True})
    qtbot.waitUntil(lambda: view.state["intelligent_approval"])
    job = view.state["photos"]["C"]["job"]
    publish(view._root / "incoming" / f"{job['index']}.json", job)
    qtbot.waitUntil(lambda: view.state["photos"]["C"]["status"] == "Reviewed", timeout=10000)
    assert "Automatic" in view._items["C"].toolTip()
    assert view.state["photos"]["A"]["status"] == "Needs Review"
    assert view.save_reviewed.isEnabled() and not view.state["saving"]
    assert not list(view._root.glob("import_requests/*.request"))


def test_recovery_retains_approval_source_for_an_explicitly_saved_result(tmp_path):
    root, jobs = session(tmp_path)
    job = jobs[0]
    Path(job["source"]).write_bytes(b"original")
    Path(job["input"]).write_bytes(b"rendition")
    incoming = root / "incoming" / f"{job['index']}.json"
    publish(incoming, job)
    verified = protocol.read_job(protocol.prepare_job(incoming, expected=job))
    master = root / "master.tif"
    master.write_bytes(b"verified fixture")
    delivery.publish({**verified, "approval_method": "automatic"}, master)
    rows = recovery.recover(root, job["catalog_id"])
    state = review.reduce({}, {
        "type": "initialize", "jobs": [row["job"] for row in rows], "recovered": rows,
    })
    assert rows[0]["status"] == "pending_import"
    assert state["photos"]["A"]["approval_method"] == "automatic"


def test_malformed_calibration_entries_leave_approval_disabled(monkeypatch):
    result = _clean(_job("A"))
    calibration = _calibration(result)
    monkeypatch.setattr(approval, "runtime_identity", lambda: {
        "build": result["analysis"]["build"], "platform": result["analysis"]["platform"],
    })
    for records in (None, (None, {}, {"configuration": []})):
        monkeypatch.setattr(approval, "CALIBRATIONS", records)
        assert not approval.available()
        assert not approval.eligible(result, {
            "opt_in": True, "current_revision": 1, "calibrations": records,
        })
    records = (None, calibration)
    monkeypatch.setattr(approval, "CALIBRATIONS", records)
    assert approval.available()
