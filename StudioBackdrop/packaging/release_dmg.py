"""Package a verified Light Work 0.1.1 build locally. Run as a module."""

import argparse
import json
from pathlib import Path
import subprocess

from StudioBackdrop.app import models, version
from StudioBackdrop.packaging import rehearsal_dmg, release_inputs, verify_install

BETA = rehearsal_dmg.ImageDesign(
    "Light Work 0.1.1", "APPLE SILICON  ·  BETA 0.1.1", "#364b65", "Light-Work-0.1.1.dmg",
)


def prepare(build, artifacts, output):
    if version.VERSION != "0.1.1":
        raise ValueError("This beta layout is specific to Light Work 0.1.1.")
    if any(path.is_symlink() for path in (build, artifacts, output)):
        raise ValueError("Use physical directories, not symbolic links.")
    build = build.resolve(strict=True)
    artifacts = artifacts.resolve(strict=True)
    if not build.is_dir() or not artifacts.is_dir():
        raise ValueError("Expected build and artifact directories.")
    if (build / "NOT FOR DISTRIBUTION.txt").exists() or build == rehearsal_dmg.REHEARSAL.resolve():
        raise ValueError("Internal rehearsals cannot be packaged as releases.")
    if output.exists():
        raise ValueError("Choose a new output directory.")
    output = output.resolve()
    if any(output.is_relative_to(root) for root in (build, artifacts, release_inputs.STUDIO.parent)):
        raise ValueError("Keep output outside the build, artifact and project directories.")

    release_inputs.verified_inputs(models.load_components(), artifacts)
    install = build / "install"
    record = build / "fingerprint.json"
    if install.is_symlink() or record.is_symlink() or not record.is_file():
        raise ValueError("Expected a physical installation and its original build fingerprint.")
    expected = json.loads(record.read_text(encoding="utf-8"))
    if not expected or verify_install.fingerprint(install) != expected:
        raise ValueError("Installation differs from the recorded release fingerprint.")
    release_inputs.verify_freezer_sources(build, "desktop", "desktop")
    release_inputs.verify_freezer_sources(build, "vision", "LightworkVision")
    if verify_install.verify(install, release=True) != expected:
        raise ValueError("Release verification differs from the build fingerprint.")

    output.mkdir(mode=0o700)
    # Keep unverified images in the private work directory. Only expose the
    # final filename after read-only extraction and a second release check.
    work = output / "verification"
    work.mkdir(mode=0o700)
    image, extracted = rehearsal_dmg.make_image(install, work, BETA)
    if verify_install.verify(extracted, release=True) != expected:
        raise ValueError("Extracted installation differs from the build fingerprint.")
    checksum = rehearsal_dmg.digest(image)
    final = output / BETA.filename
    (work / "payload.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    final.with_suffix(".dmg.sha256").write_text(f"{checksum}  {final.name}\n", encoding="ascii")
    image.rename(final)
    return final, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path, help="verified release build root")
    parser.add_argument("--artifacts", required=True, type=Path, help="original reviewed inputs")
    parser.add_argument("--output", required=True, type=Path, help="new private output directory")
    args = parser.parse_args()
    try:
        image, checksum = prepare(args.build, args.artifacts, args.output)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Release DMG blocked: {error}\n")
    print(f"{image.name} ({image.stat().st_size} bytes)\nSHA-256 {checksum}")


if __name__ == "__main__":
    main()
