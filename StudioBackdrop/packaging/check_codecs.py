"""Reject bundled HEIF and HEVC components in the desktop and detector."""

from pathlib import Path
import re
import sys


_FORBIDDEN = re.compile(
    r"(?:^|[./_-])(?:pillow[-_]heif|pyheif|(?:lib)?q(?:mac)?hei[fc]|"
    r"(?:lib)?(?:heif|heic|hevc|x265|de265|"
    r"kvazaar|openh265|hm265))(?=$|[.\d/_-])",
    re.IGNORECASE,
)
_FFMPEG = re.compile(r"(?:^|/)(?:lib)?av(?:codec|format)(?=$|[.\d_-])", re.IGNORECASE)


def check_codec_name(name):
    if _FFMPEG.search(name):
        raise ValueError(
            f"Forbidden FFmpeg library: {name}. Use the documented still-image-only "
            "OpenCV build without FFmpeg for both the desktop and detector."
        )
    if _FORBIDDEN.search(name):
        raise ValueError(f"Forbidden codec component: {name}")


def check_payload(root):
    root = root.resolve(strict=True)
    for path in root.rglob("*"):
        check_codec_name(path.relative_to(root).as_posix())


if __name__ == "__main__":
    check_payload(Path(sys.argv[1]))
