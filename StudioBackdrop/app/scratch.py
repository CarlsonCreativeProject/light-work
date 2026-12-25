"""Disk-backed review artifacts and a byte-limited decoded image cache."""

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from uuid import uuid4

import psutil

_TOKEN = re.compile(r"[0-9a-f]{32}")
_KEY = re.compile(r"[0-9a-f]{64}")
_ATTEMPT = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


class ScratchUnavailable(OSError):
    """No enabled scratch volume could satisfy the reservation."""


@dataclass(frozen=True)
class ScratchVolume:
    path: Path
    enabled: bool = True


def _key(value):
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("Invalid scratch identity")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _absolute(path):
    path = Path(path).expanduser().absolute()
    if ".." in path.parts:
        raise ValueError("Invalid scratch path")
    if sys.platform == "darwin" and len(path.parts) > 1 and path.parts[1] in {"var", "tmp", "etc"}:
        alias = Path(path.anchor) / path.parts[1]
        system_path = Path("/private") / path.parts[1]
        if alias.is_symlink() and alias.resolve() == system_path:
            path = system_path.joinpath(*path.parts[2:])
    return path


def _windows_directory(path):
    # Refuse junctions, symlinks and other directory reparse points.
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Expected a regular scratch directory")
    return path


def _open_child(parent, name, *, create=False):
    if isinstance(parent, Path):
        child = parent / name
        if create:
            child.mkdir(mode=0o700, exist_ok=True)
        return _windows_directory(child)
    if create:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
    return os.open(name, _DIRECTORY_FLAGS, dir_fd=parent)


def _close(directory):
    if isinstance(directory, int):
        os.close(directory)


def _sync(directory):
    if isinstance(directory, int):
        os.fsync(directory)


@contextmanager
def _directory(path, *, create=False):
    """Open each component without following substituted directory links."""
    anchor = Path(path.anchor)
    directory = _windows_directory(anchor) if os.name == "nt" else os.open(anchor, _DIRECTORY_FLAGS)
    try:
        for part in path.parts[1:]:
            child = _open_child(directory, part, create=create)
            _close(directory)
            directory = child
        yield directory
    finally:
        _close(directory)


def _check_private(directory):
    if isinstance(directory, int):
        info = os.fstat(directory)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("Expected a private scratch directory")


def _private_child(parent, name, *, create=False):
    child = _open_child(parent, name, create=create)
    try:
        _check_private(child)
    except ValueError:
        _close(child)
        raise
    return child


def _regular_file(directory, name):
    if isinstance(directory, Path):
        info = (directory / name).lstat()
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Expected a regular scratch artifact")
    else:
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular scratch artifact")


def _open_record(directory, name):
    if isinstance(directory, Path):
        _regular_file(directory, name)
        return (directory / name).open("rb")
    descriptor = os.open(
        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
    )
    stream = os.fdopen(descriptor, "rb")
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        stream.close()
        raise ValueError("Expected a regular scratch record")
    return stream


def _read_token(directory):
    with _open_record(directory, "identity") as stream:
        token = stream.read(33).decode("ascii")
    if not _TOKEN.fullmatch(token):
        raise ValueError("Invalid scratch identity file")
    return token


def _atomic_write(directory, name, write):
    temp = f".{uuid4().hex}.tmp"
    if isinstance(directory, Path):
        _windows_atomic_write(directory, name, temp, write)
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    descriptor = os.open(temp, flags, mode=0o600, dir_fd=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            _regular_file(directory, name)
        except FileNotFoundError:
            pass
        os.replace(temp, name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        try:
            os.unlink(temp, dir_fd=directory)
        except FileNotFoundError:
            pass


def _windows_atomic_write(directory, name, temp, write):
    staging = directory / temp
    try:
        with staging.open("xb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            _regular_file(directory, name)
        except FileNotFoundError:
            pass
        _windows_directory(directory)
        staging.replace(directory / name)
    finally:
        staging.unlink(missing_ok=True)


class ScratchStore:
    """Keep location records on the session disk and artifacts on ranked volumes."""

    def __init__(self, index_root, volumes=()):
        root = _absolute(index_root)
        self.index = root / ".scratch-index"
        self._lock = RLock()
        self._reservations = {}
        with _directory(root, create=True) as parent:
            descriptor = _private_child(parent, self.index.name, create=True)
            try:
                try:
                    owner = _read_token(descriptor)
                except FileNotFoundError:
                    owner = uuid4().hex
                    _atomic_write(descriptor, "identity", lambda stream: stream.write(owner.encode()))
            finally:
                _close(descriptor)
        self._name = f".lightwork-{owner}"
        self._legacy_name = f".studio-backdrop-{owner}"
        self.set_volumes(root, volumes)

    def set_volumes(self, root, volumes):
        ordered = tuple(
            ScratchVolume(_absolute(volume.path), volume.enabled)
            if isinstance(volume, ScratchVolume) else ScratchVolume(_absolute(volume))
            for volume in volumes
        ) or (ScratchVolume(_absolute(root)),)
        with self._lock:
            self.volumes = ordered

    @staticmethod
    def selected_volumes(index_root, selections):
        from .preferences import SESSION_DISK

        return tuple(
            ScratchVolume(Path(index_root) if volume.identity == SESSION_DISK else Path(volume.identity),
                          volume.enabled)
            for volume in selections
        )

    @classmethod
    def from_settings(cls, index_root, settings):
        return cls(index_root, cls.selected_volumes(index_root, settings.scratch_volumes))

    def _read_index(self, name):
        with _directory(self.index) as descriptor:
            _check_private(descriptor)
            try:
                stream = _open_record(descriptor, name)
            except FileNotFoundError:
                return {}
            with stream:
                values = json.load(stream)
        if not isinstance(values, dict):
            raise ValueError("Invalid scratch index")
        return values

    def _save_index(self, name, values):
        encoded = json.dumps(values).encode()
        with _directory(self.index) as descriptor:
            _check_private(descriptor)
            _atomic_write(descriptor, name, lambda stream: stream.write(encoded))

    def _records(self, session, photo):
        name = f"{session}-{photo}.json"
        values = self._read_index(name)
        if any(
            not _TOKEN.fullmatch(token) or not isinstance(hint, str) or not Path(hint).is_absolute()
            for token, hint in values.items()
        ):
            raise ValueError("Invalid scratch index")
        return name, values

    @contextmanager
    def _volume(self, path, name, *, create=False):
        with _directory(path) as parent:
            if create:
                try:
                    if isinstance(parent, Path):
                        (parent / name).mkdir(mode=0o700)
                    else:
                        os.mkdir(name, mode=0o700, dir_fd=parent)
                except FileExistsError:
                    create = False
            owned = _private_child(parent, name)
            try:
                if create:
                    token = uuid4().hex
                    _atomic_write(owned, "identity", lambda stream: stream.write(token.encode()))
                    _sync(parent)
                yield _read_token(owned), owned
            finally:
                _close(owned)

    def _candidates(self, hints):
        try:
            mounted = (
                tuple(Path(disk.mountpoint) for disk in psutil.disk_partitions())
                if os.name == "nt"
                else tuple(Path("/Volumes").iterdir())
            )
        except OSError:
            mounted = ()
        return dict.fromkeys([*(volume.path for volume in self.volumes), *hints, *mounted])

    def _find_volumes(self, records):
        if not records:
            return {}
        found = {}
        for path in self._candidates(map(Path, records.values())):
            for name in (self._name, self._legacy_name):
                try:
                    with self._volume(path, name) as (token, _):
                        if token in records:
                            found.setdefault(token, (path, name))
                except (OSError, ValueError):
                    continue
        return found

    @contextmanager
    def _photo_directory(self, owned, session, photo, *, create=False):
        session_fd = _private_child(owned, session, create=create)
        try:
            photo_fd = _private_child(session_fd, photo, create=create)
            try:
                if create:
                    _sync(session_fd)
                    _sync(owned)
                yield photo_fd
            finally:
                _close(photo_fd)
        finally:
            _close(session_fd)

    def reserve(self, session: str, photo: str, bytes_needed: int) -> Path:
        """Find an owned directory with room and durably index its volume."""
        if type(bytes_needed) is not int or bytes_needed < 0:
            raise ValueError("Scratch reservation size must be a nonnegative integer")
        session, photo = _key(session), _key(photo)
        with self._lock:
            index, records = self._records(session, photo)
            volume_index = self._read_index("volumes.json")
            if any(
                not Path(hint).is_absolute() or not isinstance(token, str) or not _TOKEN.fullmatch(token)
                for hint, token in volume_index.items()
            ):
                raise ValueError("Invalid scratch volume index")
            found = self._find_volumes({token: hint for hint, token in volume_index.items()})
            for volume in self.volumes:
                if not volume.enabled:
                    continue
                known = volume_index.get(str(volume.path))
                path, name = found.get(known, (volume.path, self._name))
                destination = path / name / session / photo
                try:
                    with self._volume(path, name, create=known is None) as (token, owned):
                        if known is not None and token != known:
                            continue
                        device = (
                            os.fstat(owned).st_dev if isinstance(owned, int)
                            else Path(owned.anchor)
                        )
                        reserved = sum(
                            size for other, (disk, size) in self._reservations.items()
                            if disk == device and other != destination
                        )
                        if shutil.disk_usage(path).free < reserved + bytes_needed:
                            continue
                        with self._photo_directory(owned, session, photo, create=True):
                            pass
                except (OSError, ValueError):
                    continue
                if known is None:
                    volume_index[str(volume.path)] = token
                    self._save_index("volumes.json", volume_index)
                if token not in records:
                    records[token] = str(volume.path)
                    self._save_index(index, records)
                self._reservations[destination] = device, bytes_needed
                return destination
        raise ScratchUnavailable(errno.ENOSPC, "No enabled scratch volume has room. Check or reconnect scratch disks.")

    def locate(self, session: str, photo: str) -> tuple[Path, ...]:
        """Return only artifacts on available indexed volumes with matching ownership."""
        session, photo = _key(session), _key(photo)
        with self._lock:
            _, records = self._records(session, photo)
            locations = []
            for token, (path, name) in self._find_volumes(records).items():
                try:
                    with self._volume(path, name) as (current, owned):
                        if token == current:
                            with self._photo_directory(owned, session, photo):
                                locations.append(path / name / session / photo)
                except (OSError, ValueError):
                    continue
            return tuple(locations)

    def release_reservation(self, directory: Path):
        with self._lock:
            self._reservations.pop(directory, None)

    def write_atomic(self, directory: Path, name: str, write) -> Path:
        """Publish a file only after the writer and its fsync succeed."""
        directory = _absolute(directory)
        if name in {"", ".", ".."} or Path(name).name != name or any(character in name for character in "\\:\0"):
            raise ValueError("Invalid scratch filename")
        if (
            len(directory.parents) < 3
            or directory.parents[1].name not in (self._name, self._legacy_name)
            or not _KEY.fullmatch(directory.name)
            or not _KEY.fullmatch(directory.parent.name)
        ):
            raise ValueError("Expected an owned scratch directory")
        session, photo = directory.parent.name, directory.name
        path = directory.parents[2]
        try:
            with self._lock:
                _, records = self._records(session, photo)
                with self._volume(path, directory.parents[1].name) as (token, owned):
                    if token not in records:
                        raise ValueError("Scratch volume is not indexed for this photo")
                    with self._photo_directory(owned, session, photo) as photo_fd:
                        _atomic_write(photo_fd, name, write)
        finally:
            self.release_reservation(directory)
        return directory / name

    def cleanup(self, session: str, photo: str) -> bool:
        """Remove one photo's owned scratch data. Retain disconnected records."""
        session, photo = _key(session), _key(photo)
        with self._lock:
            index, records = self._records(session, photo)
            if not records:
                return True
            remaining = records.copy()
            for token, (path, name) in self._find_volumes(records).items():
                try:
                    with self._volume(path, name) as (current, owned):
                        if current != token:
                            continue
                        try:
                            session_fd = _private_child(owned, session)
                        except FileNotFoundError:
                            pass
                        else:
                            try:
                                if isinstance(session_fd, Path):
                                    target = _windows_directory(session_fd / photo)
                                    shutil.rmtree(target)
                                else:
                                    if not shutil.rmtree.avoids_symlink_attacks:
                                        raise ValueError("Safe scratch cleanup is unavailable")
                                    shutil.rmtree(photo, dir_fd=session_fd)
                                _sync(session_fd)
                            except FileNotFoundError:
                                pass
                            finally:
                                _close(session_fd)
                except (OSError, ValueError):
                    continue
                del remaining[token]
                self.release_reservation(path / name / session / photo)
            if remaining != records:
                self._save_index(index, remaining)
            return not remaining

    def remove_attempt(self, session: str, photo: str, name: str) -> bool:
        """Remove an immutable render attempt from an indexed photo directory."""
        if not _ATTEMPT.fullmatch(name):
            raise ValueError("Invalid scratch attempt identity")
        session, photo = _key(session), _key(photo)
        with self._lock:
            _, records = self._records(session, photo)
            for token, (path, directory_name) in self._find_volumes(records).items():
                try:
                    with self._volume(path, directory_name) as (current, owned):
                        if current != token:
                            continue
                        with self._photo_directory(owned, session, photo) as directory:
                            if isinstance(directory, Path):
                                target = _windows_directory(directory / name)
                                shutil.rmtree(target)
                            else:
                                if not shutil.rmtree.avoids_symlink_attacks:
                                    raise ValueError("Safe scratch cleanup is unavailable")
                                shutil.rmtree(name, dir_fd=directory)
                            _sync(directory)
                            return True
                except (OSError, ValueError):
                    continue
        return False


def preview_cache_cap(total_bytes, budget_percent):
    return total_bytes * budget_percent // 100


class DecodedCache:
    """Keep recently accessed decoded objects within the current RAM budget."""

    def __init__(self, budget_percent=60):
        if not 15 <= budget_percent <= 90:
            raise ValueError("Cache budget must be between 15 and 90 percent")
        self.budget_percent = budget_percent
        self._entries = OrderedDict()
        self._bytes_used = 0
        self._lock = RLock()

    @property
    def bytes_used(self):
        with self._lock:
            return self._bytes_used

    def _budget(self):
        memory = psutil.virtual_memory()
        return min(preview_cache_cap(memory.total, self.budget_percent), memory.available)

    def _evict(self, budget):
        while self._bytes_used > budget:
            _, (_, size) = self._entries.popitem(last=False)
            self._bytes_used -= size

    def set_budget(self, budget_percent):
        if not 15 <= budget_percent <= 90:
            raise ValueError("Cache budget must be between 15 and 90 percent")
        with self._lock:
            self.budget_percent = budget_percent
            self._evict(self._budget())

    def get(self, key):
        with self._lock:
            self._evict(self._budget())
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, key, value, size_bytes):
        if type(size_bytes) is not int or size_bytes < 1:
            raise ValueError("Decoded cache entries must account for their size")
        with self._lock:
            _, old_size = self._entries.pop(key, (None, 0))
            self._bytes_used -= old_size
            budget = self._budget()
            self._evict(max(0, budget - size_bytes) if size_bytes <= budget else budget)
            if size_bytes <= budget:
                self._entries[key] = value, size_bytes
                self._bytes_used += size_bytes
