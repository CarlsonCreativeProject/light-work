"""Verify and stage a signed, file-level Light Work update."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from zipfile import BadZipFile, ZipFile

OPENSSL = "/usr/bin/openssl"
MANIFEST = "manifest.json"


def _ignored(name):
    return name == "Icon\r" or name.split("/")[-1] == ".DS_Store"


def _check_link(name, target):
    if not target or target.startswith("/") or "\0" in target:
        raise ValueError(f"Unsafe link: {name}")
    depth = name.count("/")
    for part in target.split("/"):
        if part not in ("", "."):
            depth += -1 if part == ".." else 1
        if depth < 0:
            raise ValueError(f"External link: {name}")


def fingerprint(root: Path) -> dict:
    """Hash the complete tree, including empty directories and relative links."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a local install directory")
    root = root.resolve(strict=True)
    entries = {}
    pending = [root]
    while pending:
        path = pending.pop()
        name = path.relative_to(root).as_posix()
        info = path.lstat()
        mode = stat.S_IMODE(info.st_mode)
        if _ignored(name):
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Unexpected metadata entry: {name}")
            continue
        if mode > 0o777:
            raise ValueError(f"Unsupported permissions: {name}")
        if stat.S_ISDIR(info.st_mode):
            entries[name] = ["dir", mode, None]
            pending.extend(path.iterdir())
        elif stat.S_ISLNK(info.st_mode):
            target = os.readlink(path)
            _check_link(name, target)
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"External link: {name}")
            entries[name] = ["link", mode, target]
        elif stat.S_ISREG(info.st_mode):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            entries[name] = ["file", mode, digest]
        else:
            raise ValueError(f"Unsupported entry: {name}")
    return entries


def _validate(tree):
    if not isinstance(tree, dict) or tree.get(".", [None])[0] != "dir":
        raise ValueError("Missing install root")
    for name, entry in tree.items():
        if (not isinstance(entry, list) or len(entry) != 3
                or type(entry[1]) is not int or not 0 <= entry[1] <= 0o777):
            raise ValueError("Invalid tree entry")
        if name != ".":
            if (_ignored(name) or "\0" in name or "\\" in name
                    or any(part in ("", ".", "..") for part in name.split("/"))
                    or tree.get(str(Path(name).parent), [None])[0] != "dir"):
                raise ValueError(f"Unsafe path: {name}")
        kind, _, value = entry
        if kind == "link" and isinstance(value, str):
            _check_link(name, value)
        elif kind == "file" and isinstance(value, str) and len(value) == 64:
            continue
        elif kind != "dir" or value is not None:
            raise ValueError(f"Invalid entry: {name}")


def payloads(before, after):
    """Map changed files to archive members independent of filesystem names."""
    return {
        name: f"files/{index}"
        for index, name in enumerate(sorted(after))
        if after[name][0] == "file" and before.get(name) != after[name]
    }


def _reconstruct(bundle, root, before, after):
    files = payloads(before, after)
    if sorted(bundle.namelist()) != sorted([MANIFEST, *files.values()]):
        raise ValueError("Unexpected patch members")

    # Remove old links before writing any new paths. Only real directories
    # may have children, and exclusive creation rejects case aliases.
    for name, (kind, mode, _) in sorted(before.items(), key=lambda item: len(item[0])):
        if kind == "dir":
            (root / name).chmod(mode | 0o700)
    for name, entry in sorted(before.items(), reverse=True):
        path = root / name
        if entry[0] == "dir":
            if after.get(name, [None])[0] != "dir":
                (path / ".DS_Store").unlink(missing_ok=True)
                path.rmdir()
        elif after.get(name) != entry:
            path.unlink()

    for name, (kind, mode, value) in sorted(after.items()):
        path = root / name
        if kind == "dir" and before.get(name, [None])[0] != "dir":
            path.mkdir(mode=0o700)
        elif name in files:
            with bundle.open(files[name]) as stream, path.open("xb") as output:
                shutil.copyfileobj(stream, output)
            path.chmod(mode)
        elif kind == "link" and before.get(name) != after[name]:
            path.symlink_to(value)
    for name, (kind, mode, _) in sorted(after.items(), key=lambda item: len(item[0]), reverse=True):
        if kind == "dir":
            (root / name).chmod(mode)


def stage(current: Path, destination: Path, archive: Path, signature: Path,
          public_key: bytes, source: str, target: str) -> None:
    """Publish a verified sibling tree only after all checks succeed."""
    current = current.absolute()
    destination = destination.absolute()
    if (destination.exists() or destination.is_symlink()
            or destination.resolve().is_relative_to(current.resolve())):
        raise ValueError("Expected a new destination outside the install")
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        work = Path(work)
        patch = work / "patch.zip"
        key = work / "public.pem"
        key.write_bytes(public_key)
        shutil.copyfile(archive, patch)
        signed = work / "patch.sig"
        shutil.copyfile(signature, signed)
        # LibreSSL accepts trailing bytes after a valid RSA signature.
        modulus = subprocess.run(
            [OPENSSL, "rsa", "-pubin", "-in", str(key), "-noout", "-modulus"],
            capture_output=True,
        )
        if (modulus.returncode or not modulus.stdout.startswith(b"Modulus=")
                or len(modulus.stdout.strip()[8:]) != 2 * signed.stat().st_size):
            raise ValueError("Invalid update signature")
        result = subprocess.run(
            [OPENSSL, "dgst", "-sha256", "-verify", str(key), "-signature",
             str(signed), str(patch)],
            capture_output=True,
        )
        if result.returncode:
            raise ValueError("Invalid update signature")
        try:
            with ZipFile(patch) as bundle:
                manifest = json.loads(bundle.read(MANIFEST))
                if (manifest["format"], manifest["source"], manifest["target"]) != (1, source, target):
                    raise ValueError("Wrong update format or versions")
                before, after = manifest["before"], manifest["after"]
                _validate(before)
                _validate(after)
                if fingerprint(current) != before:
                    raise ValueError("Installed files differ from the required baseline")
                root = work / "install"
                subprocess.run(["/usr/bin/ditto", str(current), str(root)], check=True)
                if fingerprint(root) != before:
                    raise ValueError("Copied files differ from the required baseline")
                _reconstruct(bundle, root, before, after)
                if fingerprint(root) != after:
                    raise ValueError("Reconstructed install differs from the signed target")
        except (BadZipFile, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as error:
            raise ValueError("Invalid update or failed install copy") from error
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        root.rename(destination)
