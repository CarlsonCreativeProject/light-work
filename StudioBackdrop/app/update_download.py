"""Launch a detached updater and fetch only this product's GitHub releases."""

import http.client
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

from .update_feed import is_newer
from .version import VERSION

_RELEASES = "https://github.com/CarlsonCreativeProject/light-work/releases/download"
_CDN = "release-assets.githubusercontent.com"


def is_supported():
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return False
    root = Path(sys.executable).resolve().parents[3]
    return (root / "Lightwork.lrplugin").is_dir() and os.access(root.parent, os.W_OK)


def queue_update(target: str):
    if not is_supported():
        raise OSError("Updates require an installed, writable copy of Light Work.")
    args = ["rollback", str(os.getpid())]
    if target != "rollback":
        if not is_newer(target, VERSION):
            raise ValueError("Expected a newer release.")
        args = ["install", str(os.getpid()), target]
    subprocess.Popen(
        [sys.executable, "--update-install", *args], cwd="/", start_new_session=True,
        env={"HOME": str(Path.home()), "PATH": "/usr/bin:/bin", "PYINSTALLER_RESET_ENVIRONMENT": "1"},
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _fetch(url, path, limit):
    for host in ("github.com", _CDN):
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != host or parts.fragment:
            raise ValueError("Unexpected release host.")
        conn = http.client.HTTPSConnection(host, timeout=30)
        try:
            request = parts.path + ("?" + parts.query if parts.query else "")
            conn.request("GET", request, headers={"User-Agent": "Light-Work"})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308) and host == "github.com":
                url = response.getheader("Location", "")
                continue
            if response.status != 200:
                raise OSError("Release file unavailable.")
            size = int(response.getheader("Content-Length", "-1"))
            if not 0 < size <= limit:
                raise ValueError("Unexpected release file size.")
            with path.open("xb") as out:
                while chunk := response.read(256 * 1024):
                    size -= len(chunk)
                    if size < 0:
                        raise ValueError("Oversized release file.")
                    out.write(chunk)
                if size:
                    raise OSError("Incomplete release file.")
            return
        finally:
            conn.close()
    raise OSError("Unexpected release redirect.")


def download(target: str, directory: Path) -> tuple[Path, Path]:
    if not is_newer(target, VERSION):
        raise ValueError("Expected a newer version.")
    archive = directory / f"Light-Work-{VERSION}-to-{target}.zip"
    signature = archive.with_suffix(".zip.sig")
    for file, limit in ((signature, 4096), (archive, 512 * 1024**2)):
        _fetch(f"{_RELEASES}/v{target}/{file.name}", file, limit)
    return archive, signature


def _result():
    return Path.home() / "Library/Application Support/Light Work/updates/result.txt"


def record_result(message: str):
    dest = _result()
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, mode="w", delete=False) as f:
        f.write(message[:500])
    os.replace(f.name, dest)


def take_result() -> str:
    path = _result()
    try:
        if not path.is_file() or path.is_symlink():
            return ""
        with path.open() as stream:
            message = stream.read(500)
        path.unlink()
        return message
    except (OSError, UnicodeError):
        return ""
