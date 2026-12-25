"""Journal reviewed image publication and exchange import records with Lightroom."""

import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import sys
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import UUID, uuid4

from . import formats

IDENTITY = (
    "session_id", "catalog_id", "photo_id", "copy_id", "index",
    "source", "input", "revision", "sha256",
)
_STAGE_PREFIX = ".lightwork-"
_STAGE_NAME = re.compile(r"\.(?:lightwork|studio-backdrop)-[a-zA-Z0-9_-]+\.tmp")


class PublicationUncertain(OSError):
    """The journal must be reconciled before releasing a saving revision."""


def _digest(path: Path) -> str:
    if path.is_symlink():
        raise ValueError("Expected a regular delivery file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _private_directory(root: Path, name: str) -> Path:
    directory = root / name
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("Expected a private delivery directory")
    return directory


def _sync_directory(directory: Path):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_record(path: Path, data: bytes):
    staging = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temp = Path(staging.name)
    try:
        with staging:
            staging.write(data)
            staging.flush()
            os.fsync(staging.fileno())
        os.replace(temp, path)
        _sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def _write_journal(path: Path, record: dict):
    _write_record(path, json.dumps(record, ensure_ascii=False).encode("utf-8"))


def _identity(job: dict) -> dict:
    identity = {key: job[key] for key in IDENTITY}
    for key in ("index", "revision"):
        minimum = 0 if key == "index" else 1
        if type(identity[key]) is not int or identity[key] < minimum:
            raise ValueError("Invalid delivery revision or selection index")
    for key, value in identity.items():
        if key not in {"index", "revision"} and (
            not isinstance(value, str) or not value or "\0" in value
        ):
            raise ValueError(f"Invalid delivery {key}")
    return identity


def _journal_path(root: Path, job: dict) -> Path:
    return root / "delivery" / f"{job['index']}-{job['revision']}.json"


def _output_path(source: Path, number: int, extension=".tif") -> Path:
    suffix = "" if number == 1 else f"-{number}"
    return source.with_name(f"{source.stem}-Edit{suffix}{extension}")


def _replacement_authorization(record):
    # A resumed job may come from the journal itself. Bind the explicit overwrite
    # choice separately so changing a numbered publication into a replacement fails.
    intent = {**record, "phase": "intended"}
    return hashlib.sha256(json.dumps(intent, sort_keys=True).encode("utf-8")).digest()


def _load_journal(path: Path, identity: dict, source: Path) -> tuple[dict, Path, Path]:
    if path.is_symlink():
        raise ValueError("Expected a private delivery journal")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or any(record.get(key) != value for key, value in identity.items()):
        raise ValueError("Delivery journal identity does not match approval")
    if (
        record.get("phase") not in {"intended", "published"}
        or type(record.get("number")) is not int
        or record["number"] < 1
        or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("master_sha256")))
        or (record.get("approved_master_sha256") is not None
            and not re.fullmatch(r"[0-9a-f]{64}", str(record["approved_master_sha256"])))
        or record.get("approval_method", "manual") not in ("manual", "automatic")
    ):
        raise ValueError("Invalid delivery journal")
    extension = record.get("extension", ".tif")
    settings = record.get("export_settings")
    if (
        extension not in formats.HOST_EXTENSIONS
        or (settings is None and extension != ".tif")
        or (settings is not None and (
            not isinstance(settings, dict) or settings != formats.normalize(settings)
            or formats.CODECS[settings["codec"]][1] != extension
        ))
        or record.get("method", "link") not in {"link", "rename", "replace"}
        or (record.get("method") == "replace") != isinstance(record.get("overwrite_receipt"), dict)
    ):
        raise ValueError("Invalid delivery format or publication method in journal")
    final = _output_path(source, record["number"], extension)
    stage = Path(record.get("stage", ""))
    if (
        str(final) != record.get("final_path")
        or stage.parent != source.parent
        or not _STAGE_NAME.fullmatch(stage.name)
    ):
        raise ValueError("Delivery journal points outside the expected destination")
    if record.get("method") == "replace":
        authorization = path.with_suffix(".overwrite")
        if (authorization.is_symlink() or not authorization.is_file()
                or authorization.read_bytes() != _replacement_authorization(record)):
            raise ValueError("Missing or inconsistent overwrite authorization.")
    return record, final, stage


def _release_stage(stage: Path, final: Path):
    """Remove only the staging hard link retained by a committed publication."""
    if (
        stage.parent != final.parent or not _STAGE_NAME.fullmatch(stage.name)
        or stage == final
    ):
        return
    try:
        if (
            stat.S_ISREG(stage.lstat().st_mode) and stat.S_ISREG(final.lstat().st_mode)
            and stage.samefile(final)
        ):
            stage.unlink()
    except OSError:
        # Cleanup may be retried when the destination becomes available.
        pass


def _stage_master(source: Path, master: Path) -> Path:
    staging = NamedTemporaryFile(
        dir=source.parent, prefix=_STAGE_PREFIX, suffix=".tmp", delete=False
    )
    stage = Path(staging.name)
    try:
        with staging, master.open("rb") as stream:
            shutil.copyfileobj(stream, staging, length=1024 * 1024)
            staging.flush()
            os.fsync(staging.fileno())
        _sync_directory(stage.parent)
    except BaseException:
        stage.unlink(missing_ok=True)
        raise
    return stage


def _file_id(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular delivery file")
    return [info.st_dev, info.st_ino]


def _rename_exclusive(stage, final):
    if sys.platform == "win32":
        # Windows os.rename fails if the destination already exists.
        os.rename(stage, final)
    elif sys.platform == "darwin":
        try:
            rename = ctypes.CDLL(None, use_errno=True).renamex_np
        except AttributeError as exc:
            raise OSError("Exclusive file rename is unavailable on this system.") from exc
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(os.fsencode(stage), os.fsencode(final), 0x00000004) != 0:  # RENAME_EXCL
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), final)
    else:
        raise OSError("Destination does not support safe, exclusive publication.")


def verify_journal_file(record, final, stage):
    """Resolve a journal without claiming an unrelated file as a completed rename."""
    renamed = (record.get("method") in {"rename", "replace"} and not stage.exists(follow_symlinks=False))
    if record["phase"] == "published" or renamed:
        if renamed and record["phase"] != "published":
            file_id = record.get("stage_id")
            if not isinstance(file_id, list) or len(file_id) != 2 or not file_id[1] or _file_id(final) != file_id:
                raise ValueError("Cannot confirm the renamed file belongs to this export. Check the destination before retrying.")
        if _digest(final) != record["master_sha256"]:
            raise ValueError("Published file no longer matches its journal")
        return True
    if _digest(stage) != record["master_sha256"]:
        raise ValueError("Staged file no longer matches its journal")
    return False


def _overwrite_target(journal, identity, source, receipt, extension):
    """Bind replacement to the last confirmed output for this photo and session."""
    if not isinstance(receipt, dict) or receipt.get("ok") is not True:
        raise ValueError("Overwriting requires a confirmed Lightroom import.")
    revision = receipt.get("revision")
    if type(revision) is not int or not 1 <= revision < identity["revision"]:
        raise ValueError("Expected an earlier exported revision.")
    previous = {**identity, "revision": revision}
    root = journal.parent.parent
    prior, final, _ = _load_journal(_journal_path(root, previous), previous, source)
    if (prior["phase"] != "published" or final.suffix != extension
            or receipt.get("final_path") != str(final)):
        raise ValueError("The previous export does not match this destination or file format.")
    request = {
        "request_id": receipt.get("request_id", ""),
        **{key: previous[key] for key in ("session_id", "catalog_id", "photo_id", "index", "revision")},
        "final_path": str(final),
    }
    response = read_receipt(root, request)
    request_path = root / "import_requests" / f"{request['request_id']}.request"
    if (not response or not response["ok"] or any(receipt.get(k) != v for k, v in request.items())
            or request_path.is_symlink()
            or request_path.parent.is_symlink() or request_path.read_bytes() != _request_payload(request)):
        raise ValueError("The previous Lightroom import could not be verified.")
    for path in journal.parent.glob(f"{identity['index']}-*.json"):
        if path != journal and int(path.stem.split("-")[1]) > revision:
            raise ValueError("A later export supersedes this Lightroom import.")
    if (source.is_symlink() or not source.is_file() or final.samefile(source)
            or final.parent.resolve(strict=True) != final.parent):
        raise ValueError("The original and the previous export must be separate, direct paths.")
    file_id = _file_id(final)
    if (prior.get("stage_id", file_id) != file_id or _digest(final) != prior["master_sha256"]
            or _file_id(final) != file_id):
        raise ValueError("The previous export changed. Save another copy instead.")
    return prior["number"], final


def _publish_locked(journal: Path, identity: dict, source: Path, master: Path, settings,
                    approval_method: str, approved_digest: str | None, overwrite_receipt) -> Path:
    if journal.exists(follow_symlinks=False):
        try:
            record, final, stage = _load_journal(journal, identity, source)
            if (record["master"] != str(master) or record.get("export_settings") != settings
                    or record.get("approved_master_sha256") != approved_digest
                    or record.get("overwrite_receipt") != overwrite_receipt):
                raise ValueError("Delivery approval names a different master or delivery format")
            if verify_journal_file(record, final, stage):
                return _commit_publication(journal, record, final, stage)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise PublicationUncertain(str(exc)) from exc
    else:
        if master.is_symlink():
            raise ValueError("Expected a verified master path")
        if not source.is_file():
            raise FileNotFoundError(f"Original photo is unavailable: {source}")
        extension = ".tif"
        if settings is None:
            # Internal callers can publish a verified TIFF master directly.
            stage = _stage_master(source, master)
        else:
            codec = settings["codec"]
            if reason := formats.unavailable_reason(codec, compression=settings["compression"], lightroom=True):
                raise ValueError(reason)
            extension = formats.CODECS[codec][1]
            with TemporaryDirectory(dir=journal.parent, prefix="encode-") as work:
                rendition = Path(identity["input"])
                work = Path(work)
                if approved_digest is None:
                    raise ValueError("Missing approved master digest")
                verified_master = work / "approved-master.tif"
                shutil.copyfile(master, verified_master)
                if _digest(verified_master) != approved_digest:
                    raise ValueError("The approved master changed. Reprocess and approve the photo again.")
                capture = rendition if rendition.is_file() else verified_master
                options = {**settings, "capture_source": capture}
                encoded = formats.encode(verified_master, options, work)
                stage = _stage_master(source, encoded)
        final = _output_path(source, 1, extension)
        try:
            stage_digest = _digest(stage)
            if settings is None and approved_digest is not None and stage_digest != approved_digest:
                raise ValueError("The approved master changed. Reprocess and approve the photo again.")
            record = {
                **identity,
                "phase": "intended",
                "method": "link",
                "approval_method": approval_method,
                "number": 1,
                "master": str(master),
                "approved_master_sha256": approved_digest,
                "master_sha256": stage_digest,
                "stage": str(stage),
                "stage_id": _file_id(stage),
                "extension": extension,
                "export_settings": settings,
                "final_path": str(final),
            }
            if overwrite_receipt is not None:
                number, final = _overwrite_target(journal, identity, source, overwrite_receipt, extension)
                record.update(method="replace", number=number,
                              final_path=str(final), overwrite_receipt=overwrite_receipt)
                _write_record(journal.with_suffix(".overwrite"), _replacement_authorization(record))
            _write_journal(journal, record)
        except BaseException:
            if not journal.exists():
                stage.unlink(missing_ok=True)
            raise

    if record.get("method") == "replace":
        if _file_id(stage) != record["stage_id"] or _digest(stage) != record["master_sha256"]:
            raise ValueError("The staged export changed.")
        try:
            number, target = _overwrite_target(journal, identity, source, overwrite_receipt, record["extension"])
            if number != record["number"] or target != final:
                raise ValueError("The previous export does not match the delivery journal.")
        except (ValueError, FileNotFoundError):
            # The verified stage still exists and replacement has not started.
            # Allow a new numbered delivery if the target changed during preparation.
            journal.unlink()
            _sync_directory(journal.parent)
            journal.with_suffix(".overwrite").unlink(missing_ok=True)
            stage.unlink()
            raise
        os.replace(stage, final)
        return _commit_publication(journal, record, final, stage)

    while True:
        try:
            if record.get("method") == "rename":
                _rename_exclusive(stage, final)
            else:
                os.link(stage, final)
            break
        except FileExistsError:
            if record.get("method") != "rename":
                try:
                    if not final.is_symlink() and final.samefile(stage):
                        break
                except FileNotFoundError:
                    continue
            record["number"] += 1
            final = _output_path(source, record["number"], record.get("extension", ".tif"))
            record["final_path"] = str(final)
            _write_journal(journal, record)
        except OSError as error:
            if record.get("method") == "rename":
                raise PublicationUncertain(f"Exclusive rename failed. Check the destination. {error}") from error
            hard_link_unsupported = (
                error.errno in {errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS}
                or (sys.platform == "win32" and getattr(error, "winerror", None) in {1, 50})
            )
            if not hard_link_unsupported:
                raise
            if sys.platform not in {"win32", "darwin"}:
                raise PublicationUncertain("Destination does not support safe, exclusive publication.") from error
            record.update(method="rename", stage_id=_file_id(stage))
            _write_journal(journal, record)

    return _commit_publication(journal, record, final, stage)


def _commit_publication(journal, record, final, stage):
    if record["phase"] != "published":
        try:
            _sync_directory(final.parent)
            _write_journal(journal, {**record, "phase": "published"})
        except OSError as exc:
            raise PublicationUncertain(str(exc)) from exc
    _release_stage(stage, final)
    return final


def publish(job: dict, master: Path) -> Path:
    """Copy an approved, verified master and commit its delivery name without clobbering."""
    identity = _identity(job)
    source = Path(identity["source"])
    root = Path(identity["input"]).parent.parent
    master = Path(master)
    if (
        str(UUID(identity["session_id"])) != identity["session_id"]
        or root.name != identity["session_id"]
        or not root.is_absolute()
        or not source.is_absolute()
        or ".." in source.parts
        or master != Path(job.get("master", master))
    ):
        raise ValueError("Delivery paths do not match the approval")
    if not master.is_absolute():
        raise ValueError("Expected a verified master path")
    settings = formats.normalize(job["export_settings"]) if job.get("export_settings") is not None else None
    approval_method = job.get("approval_method", "manual")
    if approval_method not in ("manual", "automatic"):
        raise ValueError("Invalid approval method")
    approved_digest = job.get("approved_master_sha256")
    if approved_digest is not None and (
        not isinstance(approved_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", approved_digest)
    ):
        raise ValueError("Invalid approved master digest")
    journal = _journal_path(root, identity)
    # Serialize different revisions of the same photo, including competing replacements.
    lock = journal.with_name(f"{identity['index']}.sqlite")
    # A process exit releases this lock. The separate journal survives transaction rollback.
    try:
        _private_directory(root, "delivery")
        if lock.is_symlink():
            raise ValueError("Expected a private delivery lock")
        with closing(sqlite3.connect(lock, timeout=30)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            return _publish_locked(journal, identity, source, master, settings, approval_method,
                                   approved_digest, job.get("overwrite_receipt"))
    except PublicationUncertain:
        raise
    except sqlite3.Error as exc:
        raise PublicationUncertain(f"Could not lock delivery journal: {exc}") from exc
    except Exception as exc:
        # A journal can be resumed on close or restart. Keep its revision locked.
        try:
            journal.lstat()
        except FileNotFoundError:
            pass
        except OSError as check_error:
            raise PublicationUncertain(str(check_error)) from exc
        else:
            raise PublicationUncertain(str(exc)) from exc
        raise


def _request_payload(request):
    return "\0".join(["1", *map(str, request.values())]).encode("utf-8")


def request_import(root: Path, job: dict, final: Path, *, token: str | None = None) -> dict:
    """Queue a fresh import attempt for a finished, verified publish."""
    identity = _identity(job)
    input_root = Path(job["input"]).parent.parent
    if (
        root.is_symlink() or input_root.is_symlink() or root.name != job["session_id"]
        or root.resolve(strict=True) != input_root.resolve(strict=True)
    ):
        raise ValueError("Import request does not match the session")
    _private_directory(root, "delivery")
    journal, path, _ = _load_journal(_journal_path(root, job), identity, Path(job["source"]))
    if journal["phase"] != "published" or path != final or _digest(final) != journal["master_sha256"]:
        raise ValueError("Import request does not match the published file")
    directory = _private_directory(root, "import_requests")
    _private_directory(root, "import_receipts")
    request = {
        "request_id": uuid4().hex,
        **{key: job[key] for key in ("session_id", "catalog_id", "photo_id", "index", "revision")},
        "final_path": str(final),
    }
    payload = _request_payload(request)
    if token is not None:
        if str(UUID(token)) != token:
            raise ValueError("Invalid Lightroom listener token")
        _write_record(directory / f"{request['request_id']}.{token}", b"")
    _write_record(directory / f"{request['request_id']}.request", payload)
    return request


def read_receipt(root: Path, request: dict) -> dict | None:
    """Accept only a response bound to the exact request, revision and final path."""
    request_id = request["request_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", request_id):
        return None
    path = root / "import_receipts" / f"{request_id}.json"
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Expected a private Lightroom receipt")
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if (
        not isinstance(receipt, dict)
        or any(receipt.get(key) != value for key, value in request.items())
        or type(receipt.get("index")) is not int
        or type(receipt.get("revision")) is not int
        or type(receipt.get("ok")) is not bool
        or (not receipt["ok"] and not isinstance(receipt.get("error"), str))
    ):
        raise ValueError("Lightroom response does not match the import request")
    return receipt


def confirmed_import(root: Path, job: dict, receipt: dict) -> bool:
    """Confirm a desktop acknowledgment against its durable publication record."""
    identity = _identity(job)
    journal = _journal_path(root, identity)
    record, final, stage = _load_journal(journal, identity, Path(identity["source"]))
    if record["phase"] != "published" or receipt.get("final_path") != str(final):
        return False
    request = {
        "request_id": receipt.get("request_id", ""),
        **{key: identity[key] for key in ("session_id", "catalog_id", "photo_id", "index", "revision")},
        "final_path": str(final),
    }
    response = read_receipt(root, request)
    return bool(response and response["ok"] and verify_journal_file(record, final, stage))
