"""Require independent calibration before automatically approving a render."""

import re
import sys
from platform import machine

# A release build must assign a unique ID for its exact implementation and dependencies.
BUILD_ID = None
CALIBRATIONS = ()
_CONFIGURATION = ("build", "platform", "quality", "device", "models")
_REQUIRED_CHECKS = ("subject_matte", "paper_support", "local_crossing", "sweep_transition")


def runtime_identity() -> dict:
    return {"build": BUILD_ID, "platform": f"{sys.platform}-{machine().lower()}"}


def _valid_configuration(configuration):
    return (
        isinstance(configuration, dict)
        and configuration.keys() == set(_CONFIGURATION)
        and all(isinstance(configuration[key], str) and configuration[key]
                for key in ("build", "platform", "quality", "device"))
        and isinstance(configuration["models"], dict)
        and bool(configuration["models"])
        and all(
            isinstance(name, str) and name and isinstance(digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", digest)
            for name, digest in configuration["models"].items()
        )
    )


def _calibrated(configuration, records):
    if not _valid_configuration(configuration) or not isinstance(records, (list, tuple)):
        return False
    matching = [record for record in records
                if isinstance(record, dict) and record.get("configuration") == configuration]
    if len(matching) != 1:
        return False
    record = matching[0]
    samples = record.get("sample_count")
    minimum = record.get("minimum_samples")
    accepted = record.get("approved_count")
    errors = record.get("false_approvals")
    risk = record.get("maximum_false_approval_rate")
    shoots = record.get("unseen_shoots")
    return (
        record.get("human_approved") is True
        and record.get("critical_misses") == []
        and isinstance(shoots, list) and bool(shoots)
        and all(isinstance(shoot, str) and shoot.strip() for shoot in shoots)
        and all(type(value) is int for value in (samples, minimum, accepted, errors))
        and 0 < minimum <= samples
        and 0 <= errors <= accepted <= samples and accepted > 0
        and type(risk) in (int, float)
        and 0 <= errors / accepted <= risk < 1
    )


def available() -> bool:
    """Whether any configuration for the current build and host is calibrated."""
    identity = runtime_identity()
    if not isinstance(CALIBRATIONS, (list, tuple)):
        return False
    for record in CALIBRATIONS:
        configuration = record.get("configuration") if isinstance(record, dict) else None
        if (
            _valid_configuration(configuration)
            and all(configuration.get(name) == value for name, value in identity.items())
            and _calibrated(configuration, CALIBRATIONS)
        ):
            return True
    return False


def eligible(result: dict, policy: dict) -> bool:
    """Evaluate an artifact-verified result against the current review policy.

    The caller binds the result to the current job and supplies its revision,
    manual state, opt-in and release calibration records.
    """
    if policy.get("opt_in") is not True or policy.get("manual_hold") or policy.get("edited"):
        return False
    revision = result.get("revision")
    if (type(revision) is not int or revision < 1
            or type(policy.get("current_revision")) is not int
            or revision != policy["current_revision"]
            or result.get("exportable") is not True or result.get("warnings") != []):
        return False
    analysis = result.get("analysis")
    if not isinstance(analysis, dict) or analysis.get("checks_complete") is not True:
        return False
    checks = analysis.get("required_checks")
    issues = analysis.get("issues")
    if (
        analysis.get("fallbacks") != []
        or not isinstance(checks, dict)
        or not all(name in checks for name in _REQUIRED_CHECKS)
        or not all(value is True for value in checks.values())
        or not isinstance(issues, list)
        or any(not isinstance(issue, dict) or issue.get("checked") is not True
               or issue.get("resolved") is not True for issue in issues)
    ):
        return False
    configuration = {name: analysis.get(name) for name in _CONFIGURATION}
    identity = policy.get("runtime_identity")
    if identity and any(configuration.get(name) != value for name, value in identity.items()):
        return False
    return _calibrated(configuration, policy.get("calibrations", ()))
