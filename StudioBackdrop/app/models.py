"""Resolve local models and manage explicit, verified optional installations."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from urllib.parse import urlsplit
from urllib.request import urlopen

COMPONENTS = Path(__file__).resolve().parents[1] / "packaging" / "components.json"
PROVIDERS = {"cuda": "CUDAExecutionProvider", "coreml": "CoreMLExecutionProvider"}


@lru_cache(maxsize=1)
def load_components():
    return json.loads(COMPONENTS.read_text(encoding="utf-8"))


def base_build_files(
    manifest: dict,
    *,
    root: Path | None = None,
    platform: str | None = None,
    artifact_root: Path | None = None,
    helper_packs: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Verify release components and return the base model allowlist."""
    core = manifest["core"]
    clearance = core.get("redistribution", {})
    if clearance.get("cleared") is not True or not clearance.get("evidence"):
        raise ValueError(
            "Base build blocked. Core model redistribution requires clearance."
        )
    for item in manifest["dependencies"]:
        _verify_build_component(item, platform, artifact_root)
    for pack in helper_packs:
        _verify_build_component(
            manifest["packs"][pack]["helper"], platform, artifact_root
        )
    filename = _filename(core["filename"])
    if root is not None and not _verified(root / filename, core):
        raise ValueError("Base build blocked. Core model failed verification.")
    return (filename,)


def _verify_build_component(item, platform, artifact_root):
    name = item["name"]
    clearance = item.get("redistribution", {})
    if clearance.get("cleared") is not True or not clearance.get("evidence"):
        raise ValueError(
            f"Base build blocked. {name} requires redistribution clearance."
        )
    hashes = item.get("hashes", {}).get(platform)
    if not platform or not isinstance(hashes, dict) or not hashes:
        raise ValueError(
            f"Base build blocked. {name} needs pinned artifact hashes for {platform or 'the selected platform'}."
        )
    if artifact_root is None:
        raise ValueError(
            "Base build blocked. A release artifact directory is required."
        )
    for filename, digest in hashes.items():
        path = Path(artifact_root) / _filename(filename)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Base build blocked. Invalid SHA-256 for {filename}.")
        try:
            if path.is_symlink() or not path.is_file():
                raise OSError("Expected a staged regular file.")
            with path.open("rb") as artifact:
                actual = hashlib.file_digest(artifact, "sha256").hexdigest()
        except OSError as error:
            raise ValueError(
                f"Base build blocked. Cannot read {filename}. {error}"
            ) from error
        if actual != digest:
            raise ValueError(f"Base build blocked. SHA-256 mismatch for {filename}.")


def runtime():
    import onnxruntime

    return onnxruntime


def _device(manifest, warnings):
    requested = manifest.get("device", "cpu")
    if requested == "cpu":
        return "cpu"
    provider = PROVIDERS.get(requested)
    if provider and requested in manifest.get("validated_acceleration", ()):
        try:
            ort = runtime()
            ort.disable_telemetry_events()
            if provider in ort.get_available_providers():
                return requested
        except (ImportError, OSError, RuntimeError):
            pass
    warnings.append("Acceleration unavailable or unvalidated. Using CPU.")
    return "cpu"


def _filename(name):
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or any(char in name for char in "/\\:\x00")
    ):
        raise ValueError("Invalid model filename")
    return name


@lru_cache(maxsize=64)
def _digest(path, size, mtime_ns, ctime_ns, inode):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _verified(path, item):
    if path.is_symlink():
        return False
    try:
        info = path.stat()
        return (
            path.is_file()
            and info.st_size == item["size"]
            and _digest(
                path, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino
            )
            == item["sha256"]
        )
    except OSError:
        return False


def _pack_dir(root, generation):
    if not isinstance(generation, str) or not generation.startswith("pack-"):
        raise ValueError("Invalid optional model generation")
    return root / "optional" / _filename(generation)


def _registry(root, *, read_only=False):
    registry = root / "optional" / "packs.sqlite"
    if read_only:
        return sqlite3.connect(registry.as_uri() + "?mode=ro", uri=True)
    registry.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(registry)
    con.execute(
        """CREATE TABLE IF NOT EXISTS packs (
            name TEXT PRIMARY KEY,
            version TEXT NOT NULL,
            current_dir TEXT NOT NULL,
            previous_version TEXT,
            previous_dir TEXT
        )"""
    )
    return con


def _resolve_optional(root, manifest, warnings):
    registry = root / "optional" / "packs.sqlite"
    if not registry.is_file():
        return {}, set()
    selected = {}
    managed = set()
    try:
        with closing(_registry(root, read_only=True)) as con:
            rows = con.execute(
                "SELECT name, version, current_dir FROM packs"
            ).fetchall()
        for name, version, generation in rows:
            if not all(isinstance(value, str) for value in (name, version, generation)):
                raise ValueError("Invalid optional model registry entry")
            pack = manifest["packs"][name]
            managed.add(name)
            items = pack["releases"][version]
            paths = {
                _filename(item["filename"]): _pack_dir(root, generation)
                / item["filename"]
                for item in items
            }
            if all(_verified(paths[item["filename"]], item) for item in items):
                selected.update(paths)
            else:
                warnings.append(
                    f"Optional model pack {name} unavailable. Review subject detail."
                )
    except (ValueError, KeyError, sqlite3.Error):
        warnings.append("Optional model registry unavailable. Review subject detail.")
        return {}, set(manifest["packs"])
    return selected, managed


def resolve_models(root: Path, manifest: dict) -> dict:
    """Resolve verified files and an eligible device without writing or networking."""
    root = Path(root).resolve()
    warnings = []
    core = manifest["core"]
    core_path = root / _filename(core["filename"])
    core_ready = _verified(core_path, core)
    if not core_ready:
        warnings.append("Core model unavailable. Supply a foreground mask.")
    device = _device(manifest, warnings)
    pack_root = Path(manifest.get("pack_root", root)).resolve()
    optional, managed = _resolve_optional(pack_root, manifest, warnings)
    if manifest.get("allow_local_models"):
        for name, pack in manifest["packs"].items():
            if name in managed:
                continue
            items = pack["releases"][pack["default"]]
            paths = {
                item["filename"]: root / _filename(item["filename"]) for item in items
            }
            if all(_verified(paths[item["filename"]], item) for item in items):
                optional.update(paths)
            elif any(path.exists() for path in paths.values()):
                warnings.append(
                    f"Local model pack {name} unavailable. Review subject detail."
                )
    return {
        "core_ready": core_ready,
        "core_path": core_path,
        "device": device,
        "optional_models": optional,
        "checks_complete": not warnings,
        "warnings": warnings,
    }


def configured_models(core_path):
    manifest = {
        **load_components(),
        "device": os.environ.get("STUDIO_DEVICE", "cpu"),
        "allow_local_models": not getattr(sys, "frozen", False),
        "pack_root": pack_storage(),
    }
    directory = Path(core_path).parent
    if getattr(sys, "frozen", False):
        from .preflight import frozen_core_directory

        directory = frozen_core_directory(Path(sys._MEIPASS))
    return resolve_models(directory, manifest)


def pack_storage():
    override = os.environ.get("STUDIO_PACK_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        parent = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        parent = Path.home() / "Library" / "Application Support"
    else:
        parent = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        return _migrate_pack_storage(parent / "lightwork", parent / "studio-backdrop")
    return _migrate_pack_storage(parent / "Lightwork", parent / "StudioBackdrop")


def _migrate_pack_storage(root, previous):
    def stop_if_busy(status, _remaining, _total):
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise sqlite3.OperationalError("Previous model registry is busy")

    destination = root / "optional"
    registry = destination / "packs.sqlite"
    if registry.is_file() or not (previous / "optional" / "packs.sqlite").is_file():
        return root
    try:
        if destination.is_symlink() or (destination.exists() and any(destination.iterdir())):
            # Leave other contents in place. A concurrent migration may already be published.
            return root if registry.is_file() else previous
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".lightwork-packs-", dir=root) as temp:
            staging_root = Path(temp)
            with closing(_registry(previous.resolve(), read_only=True)) as source:
                with closing(_registry(staging_root)) as snapshot:
                    source.backup(snapshot, progress=stop_if_busy)
                    generations = snapshot.execute("SELECT current_dir, previous_dir FROM packs").fetchall()
            for generation in {name for row in generations for name in row if name is not None}:
                folder = _pack_dir(previous, generation)
                if folder.is_symlink():
                    raise ValueError("Invalid optional model generation directory")
                shutil.copytree(folder, _pack_dir(staging_root, generation), symlinks=True)
            # Publish the registry and its generations together. The old installation remains usable.
            (staging_root / "optional").rename(destination)
    except (OSError, ValueError, sqlite3.Error):
        return root if registry.is_file() else previous
    return root


def _download(item, target):
    url = item["source"]
    if urlsplit(url).scheme != "https":
        raise ValueError("Optional downloads require HTTPS")
    digest = hashlib.sha256()
    size = 0
    with urlopen(url, timeout=30) as response, target.open("xb") as stream:
        if urlsplit(response.geturl()).scheme != "https":
            raise ValueError("Optional downloads require HTTPS")
        while chunk := response.read(1024 * 1024):
            size += len(chunk)
            if size > item["size"]:
                raise ValueError(f"Unexpected size for {target.name}")
            digest.update(chunk)
            stream.write(chunk)
        if size != item["size"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f"Unexpected size or SHA-256 for {target.name}")
        stream.flush()
        os.fsync(stream.fileno())


def _cleanup_generations(root, generations, operation):
    def ignore_missing(_function, _path, error):
        if not isinstance(error, FileNotFoundError):
            raise error

    failures = []
    for generation in generations:
        if generation is None:
            continue
        try:
            shutil.rmtree(_pack_dir(root, generation), onexc=ignore_missing)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            failures.append(f"{generation!r} ({error})")
    if failures:
        raise OSError(
            f"Pack {operation}, but cleanup failed for {', '.join(failures)}."
        )


def install_pack(root: Path, manifest: dict, name: str, *, version=None):
    """Download the requested release and switch the active pointer after verification."""
    root = Path(root).resolve()
    pack = manifest["packs"][name]
    version = version or pack["default"]
    items = pack["releases"][version]
    folder = root / "optional"
    folder.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix="pack-", dir=folder))
    try:
        for item in items:
            _download(item, staging / _filename(item["filename"]))
        with closing(_registry(root)) as con, con:
            con.execute("BEGIN IMMEDIATE")
            previous = con.execute(
                "SELECT version, current_dir, previous_dir FROM packs WHERE name = ?",
                (name,),
            ).fetchone()
            version_before, dir_before, obsolete = previous or (None, None, None)
            con.execute(
                "REPLACE INTO packs VALUES (?, ?, ?, ?, ?)",
                (name, version, staging.name, version_before, dir_before),
            )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _cleanup_generations(root, (obsolete,), "activated")


def rollback_pack(root: Path, manifest: dict, name: str):
    """Reactivate the previous release after verifying its current bytes."""
    root = Path(root).resolve()
    with closing(_registry(root)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "SELECT version, current_dir, previous_version, previous_dir FROM packs WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None or row[3] is None:
            raise ValueError("No prior optional model release")
        version, current, previous_version, previous = row
        releases = manifest["packs"][name]["releases"]
        if (
            not all(isinstance(value, str) for value in row)
            or previous_version not in releases
        ):
            raise ValueError("Invalid optional model rollback entry")
        _pack_dir(root, current)
        previous_path = _pack_dir(root, previous)
        if not all(
            _verified(previous_path / _filename(item["filename"]), item)
            for item in releases[previous_version]
        ):
            raise ValueError("Prior optional model release failed verification")
        con.execute(
            "REPLACE INTO packs VALUES (?, ?, ?, ?, ?)",
            (name, previous_version, previous, version, current),
        )


def uninstall_pack(root: Path, manifest: dict, name: str):
    """Detach and remove the downloaded files for the requested pack."""
    if name not in manifest["packs"]:
        raise ValueError("Unknown optional model pack")
    root = Path(root).resolve()
    with closing(_registry(root)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "SELECT current_dir, previous_dir FROM packs WHERE name = ?", (name,)
        ).fetchone()
        con.execute("DELETE FROM packs WHERE name = ?", (name,))
    _cleanup_generations(root, row or (), "uninstalled")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    manifest = load_components()
    parser.add_argument(
        "--root",
        type=Path,
        help="Optional model storage directory",
    )
    parser.add_argument("action", choices=("install", "rollback", "uninstall"))
    parser.add_argument("pack", choices=manifest["packs"])
    args = parser.parse_args(argv)
    operations = {
        "install": install_pack,
        "rollback": rollback_pack,
        "uninstall": uninstall_pack,
    }
    try:
        root = args.root if args.root is not None else pack_storage()
        operations[args.action](root, manifest, args.pack)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
