"""Run as a separate frozen process. Exchange complete installations on macOS."""

import ctypes
import fcntl
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from xml.parsers.expat import ExpatError

from .version import DESKTOP_IDENTIFIER, VERSION

_APP = "Light Work.app"
_LAUNCHER = Path(_APP) / "Contents/MacOS/Lightwork"
_TIMEOUT = 24 * 60 * 60


def installation() -> Path:
    executable = Path(sys.executable)
    if (sys.platform != "darwin" or not getattr(sys, "frozen", False)
            or executable.resolve(strict=True) != executable
            or executable.parts[-4:] != _LAUNCHER.parts):
        raise ValueError("Updates require an installed Mac copy of Light Work.")
    return executable.parents[3]


def backup_path(current: Path) -> Path:
    return current.parent / f".{current.name}.rollback" / "previous"


def _owned_directory(path: Path, *, private=False):
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & (0o077 if private else 0o022)):
        raise ValueError(f"Unsafe update directory: {path}")


def _check_location(current: Path):
    if current.resolve(strict=True) != current:
        raise ValueError("Use a directly installed folder for updates.")
    _owned_directory(current)
    parent = current.parent
    info = parent.stat()
    if parent != Path("/Applications") or info.st_uid != 0:
        _owned_directory(parent)
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError("Light Work needs write access to the installation’s parent folder.")


def _version(value: str) -> tuple[int, ...]:
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", value):
        raise ValueError("Invalid Light Work version.")
    return tuple(map(int, value.split(".")))


def _metadata(folder: Path) -> str:
    plist = folder / _APP / "Contents/Info.plist"
    launcher = folder / _LAUNCHER
    if (plist.resolve(strict=True) != plist or launcher.resolve(strict=True) != launcher
            or not launcher.is_file() or not os.access(launcher, os.X_OK)):
        raise ValueError("Invalid Light Work bundle layout.")
    info = plistlib.loads(plist.read_bytes())
    if (info.get("CFBundleIdentifier") != DESKTOP_IDENTIFIER
            or info.get("CFBundleExecutable") != _LAUNCHER.name):
        raise ValueError("Unexpected Light Work bundle identity.")
    version = info["CFBundleShortVersionString"]
    _version(version)
    return version


def _previous(current: Path) -> tuple[Path, dict]:
    previous = backup_path(current)
    _owned_directory(previous.parent, private=True)
    _owned_directory(previous)
    record = previous.parent / "previous.json"
    if record.is_symlink() or not record.is_file():
        raise ValueError("Missing rollback record.")
    saved = json.loads(record.read_bytes())
    if (saved["installed"] != VERSION or saved["version"] != _metadata(previous)
            or _version(saved["version"]) >= _version(VERSION)):
        raise ValueError("The backup does not match this installation.")
    return previous, saved


def can_rollback() -> bool:
    try:
        current = installation()
        _check_location(current)
        _previous(current)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ExpatError):
        return False
    return True


def _busy(parent_pid: int) -> bool:
    output = subprocess.check_output(
        ["/bin/ps", "-axww", "-o", "pid=", "-o", "comm="], timeout=10,
    )
    found_self = False
    busy = False
    for line in output.splitlines():
        pid, command = line.split(None, 1)
        if int(pid) == os.getpid():
            found_self = True
            continue
        name = command.rsplit(b"/", 1)[-1].lower()
        if (int(pid) == parent_pid or name in {b"lightwork", b"light work", b"lightworkvision"}
                or b"lightroom classic" in command.lower()):
            busy = True
    if not found_self:
        raise RuntimeError("Could not confirm which applications are running.")
    return busy


def _wait(parent_pid: int):
    deadline = time.monotonic() + _TIMEOUT
    while _busy(parent_pid):
        if time.monotonic() >= deadline:
            raise TimeoutError("Quit Light Work and Lightroom Classic before trying again.")
        time.sleep(3)


def _verify(folder: Path, version: str):
    if _metadata(folder) != version:
        raise ValueError("Unexpected Light Work version.")
    for bundle in (folder / _APP, folder / "LightworkVision/LightworkVision"):
        if bundle.resolve(strict=True) != bundle:
            raise ValueError("Unexpected bundle link.")
        subprocess.run(
            ["/usr/bin/codesign", "--verify", "--deep", "--strict", str(bundle)],
            check=True, timeout=120, capture_output=True,
        )
    report = subprocess.run(
        [str(folder / _LAUNCHER), "--preflight"], cwd=folder.parent,
        env={"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin"},
        check=True, timeout=120, capture_output=True,
    )
    if json.loads(report.stdout).get("ok") is not True:
        raise ValueError("Light Work failed its installation check.")


def _swap(first: Path, second: Path):
    # RENAME_SWAP exchanges the directories in one operation, including across
    # parents on the same volume. Never fall back to a sequence of renames.
    rename = ctypes.CDLL(None, use_errno=True).renameatx_np
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if rename(-2, os.fsencode(first), -2, os.fsencode(second), 0x00000002):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _exchange(current: Path, candidate: Path, version: str, parent_pid: int, expected: dict):
    from .delta import fingerprint

    if fingerprint(candidate) != expected:
        raise ValueError("The candidate changed before verification.")
    _verify(candidate, version)
    if fingerprint(candidate) != expected:
        raise ValueError("The candidate changed during verification.")
    if _busy(parent_pid):
        raise RuntimeError("Light Work or Lightroom Classic reopened during verification.")
    _swap(current, candidate)
    try:
        if fingerprint(current) != expected:
            raise ValueError("The installation changed during replacement.")
        _verify(current, version)
        if fingerprint(current) != expected:
            raise ValueError("The installation changed during its final check.")
    except Exception as error:
        try:
            _swap(current, candidate)
        except Exception as recovery_error:
            raise RuntimeError(f"Automatic recovery failed. Previous folder: {candidate}") from recovery_error
        raise RuntimeError("Post-installation check failed. The original folder was restored.") from error


def _prune(folder: Path, record: Path):
    """Remove only an intact, recorded updater backup after successful verification."""
    from .delta import fingerprint

    try:
        _owned_directory(folder)
        if record.is_symlink() or not record.is_file():
            return
        saved = json.loads(record.read_bytes())
        key = "installed_fingerprint" if saved.get("restored") is True else "fingerprint"
        if fingerprint(folder) != saved[key]:
            return
        shutil.rmtree(folder)
        record.unlink()
    except (OSError, ValueError, TypeError, KeyError):
        # A changed or unreadable backup belongs to the user.
        return


def _install(current: Path, parent_pid: int, target: str):
    from .delta import fingerprint, stage
    from .update_download import download
    from .update_key import PUBLIC_KEY

    if _version(target) <= _version(VERSION):
        raise ValueError("Choose a newer Light Work version.")
    previous = backup_path(current)
    with tempfile.TemporaryDirectory(dir=previous.parent) as temp:
        archive, signature = download(target, Path(temp))
        _wait(parent_pid)
        transaction = Path(tempfile.mkdtemp(dir=previous.parent))
        candidate = transaction / "installation"
        stage(current, candidate, archive, signature, PUBLIC_KEY, VERSION, target)
    _owned_directory(candidate)
    record = transaction / "previous.json"
    expected = fingerprint(candidate)
    record.write_text(json.dumps({
        "version": VERSION, "installed": target, "fingerprint": fingerprint(current),
        "installed_fingerprint": expected,
    }))
    _exchange(current, candidate, target, parent_pid, expected)
    # Preserve the prior backup and the new recovery record even if publishing
    # the new rollback slot fails. Never recursively clean a swapped folder.
    saved = previous.parent / "previous.json"
    try:
        if previous.exists() or previous.is_symlink():
            _owned_directory(previous)
            previous.rename(transaction / "older")
        if saved.exists() or saved.is_symlink():
            saved.rename(transaction / "older.json")
        candidate.rename(previous)
        record.rename(saved)
    except OSError as error:
        raise RuntimeError(f"Installed {target}. Check the rollback folders in {previous.parent}.") from error
    _prune(transaction / "older", transaction / "older.json")
    try:
        transaction.rmdir()
    except OSError:
        # A retained older backup can keep this folder nonempty.
        pass


def _rollback(current: Path, parent_pid: int) -> str:
    from .delta import fingerprint

    previous, saved = _previous(current)
    _wait(parent_pid)
    if (fingerprint(previous) != saved["fingerprint"]
            or fingerprint(current) != saved["installed_fingerprint"]):
        raise ValueError("The installation or backup has changed. Rollback cancelled.")
    _exchange(current, previous, saved["version"], parent_pid, saved["fingerprint"])
    # The helper still runs from the displaced folder. Keep it until the next
    # installation, which can verify it against the installed fingerprint.
    saved["restored"] = True
    (previous.parent / "previous.json").write_text(json.dumps(saved))
    return saved["version"]


def _run(argv: list[str]) -> str:
    if not argv or (argv[0], len(argv)) not in {("install", 3), ("rollback", 2)}:
        raise ValueError("Invalid update request.")
    parent_pid = int(argv[1])
    if parent_pid <= 1 or parent_pid == os.getpid():
        raise ValueError("Invalid Light Work process ID.")
    current = installation()
    _check_location(current)
    directory = backup_path(current).parent
    directory.mkdir(mode=0o700, exist_ok=True)
    _owned_directory(directory, private=True)
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    with os.fdopen(os.open(directory / "lock", flags, 0o600), "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another update is already running.") from error
        if _metadata(current) != VERSION:
            raise ValueError("Light Work changed before the update started.")
        if argv[0] == "rollback":
            return f"Restored Light Work {_rollback(current, parent_pid)}."
        _install(current, parent_pid, argv[2])
        return f"Installed Light Work {argv[2]}."


def main(argv: list[str]) -> int:
    from .update_download import record_result

    try:
        message = _run(argv)
    except Exception as error:
        record_result(f"Light Work update failed. {error}")
        return 1
    record_result(message)
    return 0
