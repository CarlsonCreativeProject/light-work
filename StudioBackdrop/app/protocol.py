"""Validate Lightroom's version 1 rendition handoff."""

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID


def _load_record(path: Path, directory: str) -> dict:
    path = Path(path)
    if path.suffix != ".json" or path.parent.name != directory:
        raise ValueError("Expected a published JSON record")
    if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise ValueError("Record must be stored in its private session")

    try:
        job = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(job, dict) or type(job.get("version")) is not int or job["version"] != 1:
            raise ValueError("Unsupported job version")
        for key in ("session_id", "catalog_id", "photo_id", "copy_id", "source", "input"):
            value = job[key]
            if not isinstance(value, str) or not value or "\0" in value:
                raise ValueError(f"Invalid {key}")
        for key, minimum in (("index", 0), ("revision", 1)):
            if type(job[key]) is not int or job[key] < minimum:
                raise ValueError(f"Invalid {key}")
        root = path.parent.parent.resolve(strict=True)
        if str(UUID(job["session_id"])) != job["session_id"] or job["session_id"] != root.name:
            raise ValueError("Session ID does not match record location")
        if path.name != f"{job['index']}.json":
            raise ValueError("Selection index does not match record location")

        source = Path(job["source"])
        rendition = Path(job["input"])
        expected = root / "input" / f"{job['index']}.tif"
        if not source.is_absolute() or ".." in source.parts or source.resolve().is_relative_to(root):
            raise ValueError("Source must be an absolute original path outside the session")
        if (
            not rendition.is_absolute()
            or ".." in rendition.parts
            or rendition.resolve(strict=True) != expected
            or rendition.is_symlink()
            or rendition.parent.is_symlink()
            or not rendition.is_file()
            or rendition.parent.resolve() != expected.parent
        ):
            raise ValueError("Rendition must match the selection index in the session input directory")
    except (KeyError, TypeError, OSError, RuntimeError) as exc:
        raise ValueError("Invalid or incomplete job record") from exc
    return job


def _rendition_hash(job: dict) -> str:
    try:
        with Path(job["input"]).open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    except OSError as exc:
        raise ValueError("Cannot hash the Lightroom rendition") from exc


def read_job(path: Path) -> dict:
    """Read an immutable ready job and verify its pinned Lightroom rendition."""
    job = _load_record(path, "jobs")
    digest = job.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Missing or invalid rendition SHA-256")
    if _rendition_hash(job) != digest:
        raise ValueError("Rendition SHA-256 does not match job")
    return job


def prepare_job(path: Path, *, expected: dict | None = None) -> Path:
    """Hash a finished Lightroom rendition and publish the immutable ready job."""
    path = Path(path)
    job = _load_record(path, "incoming")
    if expected is not None and job != expected:
        raise ValueError("Rendition record does not match its session manifest")
    if "sha256" in job:
        raise ValueError("Only Python may hash a Lightroom rendition")
    job["sha256"] = _rendition_hash(job)
    ready = path.parent.parent / "jobs" / path.name
    ready.parent.mkdir(exist_ok=True)
    if ready.parent.is_symlink():
        raise ValueError("Job directory must be stored in its private session")

    staging = NamedTemporaryFile(dir=ready.parent, suffix=".tmp", delete=False)
    temp = Path(staging.name)
    try:
        with staging:
            staging.write(json.dumps(job, ensure_ascii=False).encode("utf-8"))
        try:
            os.link(temp, ready)
        except FileExistsError:
            if read_job(ready) != job:
                raise ValueError("Job already exists with different rendition metadata")
    finally:
        temp.unlink(missing_ok=True)
    return ready
