"""Generate, sign and rehearse a patch from two verified installer extractions."""

import argparse
from pathlib import Path
import tempfile

from StudioBackdrop.app import delta, update_install
from StudioBackdrop.app.update_key import PUBLIC_KEY
from StudioBackdrop.app.version import VERSION
from StudioBackdrop.packaging import make_delta, verify_install


def prepare(previous, current, key, output):
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new patch output path.")
    for root in (previous, current):
        if key.resolve().is_relative_to(root.resolve()) or output.resolve().is_relative_to(root.resolve()):
            raise ValueError("Keep keys and output outside installations.")
    if key.is_symlink() or not key.is_file() or key.stat().st_mode & 0o077:
        raise ValueError("Use a private key readable only by its owner.")
    source = update_install._metadata(previous)
    if update_install._metadata(current) != VERSION:
        raise ValueError("Target must match the version of this checkout.")
    update_install._verify(previous, source)
    verify_install.verify(current, release=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        work = Path(folder)
        pair = work / "assets"
        archive, signature = make_delta.make(previous, current, source, VERSION, key, pair)
        if archive.stat().st_size > 512 * 1024**2:
            raise ValueError("Patch exceeds download limit. Use the full installer.")
        staged = work / "staged"
        delta.stage(previous, staged, archive, signature, PUBLIC_KEY, source, VERSION)
        if delta.fingerprint(staged) != delta.fingerprint(current):
            raise ValueError("Patch output differs from release.")
        update_install._verify(staged, VERSION)
        pair.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "key", "output"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
