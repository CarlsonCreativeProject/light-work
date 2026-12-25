"""Create an incremental update from two complete Light Work folders."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from StudioBackdrop.app import delta


def make(old_folder, new_folder, source, target, private_key, output_dir):
    if not all(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", v) for v in (source, target)):
        raise ValueError("Expected numeric X.Y.Z versions")
    if tuple(map(int, source.split("."))) >= tuple(map(int, target.split("."))):
        raise ValueError("Target must be newer than source")
    if any(output_dir.resolve().is_relative_to(folder.resolve()) for folder in (old_folder, new_folder)):
        raise ValueError("Output must be outside both installs")
    before = delta.fingerprint(old_folder)
    after = delta.fingerprint(new_folder)
    delta._validate(before)
    delta._validate(after)
    manifest = {"format": 1, "source": source, "target": target, "before": before, "after": after}
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"Light-Work-{source}-to-{target}.zip"
    signature = archive.with_suffix(".zip.sig")
    with tempfile.TemporaryDirectory(dir=output_dir) as work:
        patch = Path(work) / archive.name
        signed = Path(work) / signature.name
        with ZipFile(patch, "w", ZIP_DEFLATED, compresslevel=6) as bundle:
            bundle.writestr(delta.MANIFEST, json.dumps(manifest, sort_keys=True))
            for name, member in delta.payloads(before, after).items():
                bundle.write(new_folder / name, member)
        if delta.fingerprint(new_folder) != after:
            raise ValueError("Target changed during packaging")
        subprocess.run(
            [delta.OPENSSL, "dgst", "-sha256", "-sign", str(private_key.absolute()),
             "-out", str(signed), str(patch)],
            check=True,
        )
        signed.replace(signature)
        patch.replace(archive)
    return archive, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_folder", type=Path)
    parser.add_argument("new_folder", type=Path)
    parser.add_argument("source_version")
    parser.add_argument("target_version")
    parser.add_argument("private_key", type=Path)
    parser.add_argument("output_dir", type=Path)
    for path in make(*vars(parser.parse_args()).values()):
        print(path)


if __name__ == "__main__":
    main()
