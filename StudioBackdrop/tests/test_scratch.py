import errno
from pathlib import Path
from types import SimpleNamespace

import pytest

from StudioBackdrop.app import scratch


def _volumes(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    return first, second


def test_reservation_uses_current_priority(tmp_path):
    first, second = _volumes(tmp_path)
    index = tmp_path / "index"
    assert scratch.ScratchStore(index, [first, second]).reserve("session", "photo", 10).is_relative_to(first)
    changed = scratch.ScratchStore(index, [second, first])
    assert changed.reserve("session", "photo", 10).is_relative_to(second)
    assert {first, second} == {path.parents[2] for path in changed.locate("session", "photo")}


def test_legacy_indexed_scratch_recovers_alongside_new_volumes(tmp_path):
    first, second = _volumes(tmp_path)
    index = tmp_path / "index"
    earlier = scratch.ScratchStore(index, [first])
    earlier._name = earlier._legacy_name
    directory = earlier.reserve("session", "photo", 10)
    assert directory.parents[1].name.startswith(".studio-backdrop-")
    earlier.write_atomic(directory, "master", lambda stream: stream.write(b"legacy pixels"))

    current = scratch.ScratchStore(index, [second, first])
    assert current.locate("session", "photo") == (directory,)
    assert (directory / "master").read_bytes() == b"legacy pixels"
    assert current.reserve("session", "photo", 10).parents[1].name.startswith(".lightwork-")
    assert current.cleanup("session", "photo")
    assert not directory.exists()
    assert current.locate("session", "photo") == ()


def test_reservation_skips_disabled_and_full_volumes(tmp_path, monkeypatch):
    first, second = _volumes(tmp_path)
    monkeypatch.setattr(
        scratch.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=0 if Path(path).is_relative_to(first) else 100),
    )
    store = scratch.ScratchStore(tmp_path / "index", [first, second])
    assert store.reserve("session", "photo", 100).is_relative_to(second)
    with pytest.raises(scratch.ScratchUnavailable):
        store.reserve("session", "other", 101)
    disabled = scratch.ScratchStore(tmp_path / "index", [scratch.ScratchVolume(second, False)])
    with pytest.raises(scratch.ScratchUnavailable):
        disabled.reserve("session", "photo", 1)


def test_failed_write_leaves_last_complete_artifact(tmp_path):
    first, second = _volumes(tmp_path)
    store = scratch.ScratchStore(tmp_path / "index", [first, second])
    directory = store.reserve("session", "photo", 10)
    complete = store.write_atomic(directory, "master", lambda stream: stream.write(b"finished"))

    def disk_full(stream):
        stream.write(b"unfinished")
        raise OSError(errno.ENOSPC, "storage full")

    with pytest.raises(OSError) as error:
        store.write_atomic(directory, "master", disk_full)
    assert error.value.errno == errno.ENOSPC
    assert complete.read_bytes() == b"finished"
    assert list(directory.iterdir()) == [complete]


def test_remounted_disk_recovers_and_cleanup_leaves_neighbors(tmp_path):
    first, second = _volumes(tmp_path)
    index = tmp_path / "index"
    store = scratch.ScratchStore(index, [first, second])
    directory = store.reserve("session", "photo", 10)
    store.write_atomic(directory, "master", lambda stream: stream.write(b"done"))
    unrelated = first / "unrelated.tif"
    unrelated.write_bytes(b"original")
    another = store.reserve("session", "other", 10)
    unplugged = first.rename(tmp_path / "unplugged")
    assert store.locate("session", "photo") == ()
    assert not store.cleanup("session", "photo")
    assert store.reserve("session", "new-photo", 10).is_relative_to(second)

    remounted = unplugged.rename(tmp_path / "remounted")
    store = scratch.ScratchStore(index, [remounted, second])
    (located,) = store.locate("session", "photo")
    assert (located / "master").read_bytes() == b"done"
    assert store.cleanup("session", "photo")
    assert not located.exists()
    assert (remounted / unrelated.relative_to(first)).read_bytes() == b"original"
    assert (remounted / another.relative_to(first)).is_dir()


def test_symlink_substitution_cannot_target_neighbor(tmp_path):
    first, second = _volumes(tmp_path)
    store = scratch.ScratchStore(tmp_path / "index", [first, second])
    directory = store.reserve("session", "photo", 10)
    neighbor = tmp_path / "neighbor"
    neighbor.mkdir()
    original = neighbor / "master"
    original.write_bytes(b"original")
    directory.rmdir()
    directory.symlink_to(neighbor, target_is_directory=True)

    with pytest.raises((OSError, ValueError)):
        store.write_atomic(directory, "master", lambda stream: stream.write(b"changed"))
    assert store.locate("session", "photo") == ()
    assert not store.cleanup("session", "photo")
    assert store.reserve("session", "photo", 10).is_relative_to(second)
    assert original.read_bytes() == b"original"


def test_atomic_write_refuses_escape_and_symlink_file(tmp_path):
    store = scratch.ScratchStore(tmp_path / "index")
    directory = store.reserve("session", "photo", 10)
    original = tmp_path / "original"
    original.write_bytes(b"original")
    (directory / "master").symlink_to(original)
    for name in ("../master", "master"):
        with pytest.raises((OSError, ValueError)):
            store.write_atomic(directory, name, lambda stream: stream.write(b"changed"))
    assert original.read_bytes() == b"original"


def test_cache_evicts_least_recently_used_by_bytes(monkeypatch):
    monkeypatch.setattr(
        scratch.psutil, "virtual_memory", lambda: SimpleNamespace(total=100, available=100),
    )
    cache = scratch.DecodedCache(budget_percent=60)
    cache.put("old", "old data", 25)
    cache.put("cold", "cold data", 25)
    assert cache.get("old") == "old data"
    cache.put("new", "new data", 20)
    assert cache.get("cold") is None
    assert cache.bytes_used == 45


def test_cache_respects_available_headroom(monkeypatch):
    memory = SimpleNamespace(total=100, available=100)
    monkeypatch.setattr(scratch.psutil, "virtual_memory", lambda: memory)
    cache = scratch.DecodedCache(budget_percent=60)
    cache.put("first", "decoded", 50)
    memory.available = 10
    assert cache.get("first") is None
    cache.put("oversize", "decoded", 11)
    assert cache.bytes_used == 0


def test_recovery_uses_scratch_preferences(tmp_path):
    from StudioBackdrop.app import recovery

    first, second = _volumes(tmp_path)
    settings = SimpleNamespace(scratch_volumes=(
        SimpleNamespace(identity=str(first), enabled=False),
        SimpleNamespace(identity=str(second), enabled=True),
    ))
    index = tmp_path / "index"
    directory = scratch.ScratchStore.from_settings(index, settings).reserve("session", "photo", 10)
    assert directory.is_relative_to(second)
    assert recovery.recover_scratch(index, settings, "session", "photo") == (directory,)


def test_replaced_mount_does_not_receive_new_photo_reservations(tmp_path):
    first, second = _volumes(tmp_path)
    index = tmp_path / "index"
    scratch.ScratchStore(index, [first, second]).reserve("session", "old-photo", 10)
    first.rename(tmp_path / "disconnected")
    first.mkdir()
    store = scratch.ScratchStore(index, [first, second])
    assert store.reserve("session", "new-photo", 10).is_relative_to(second)
    assert not list(first.iterdir())
