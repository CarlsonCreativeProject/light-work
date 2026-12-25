"""Record a frozen installation and collect private evidence from build environments.

Run from Photo Editing with StudioBackdrop/.venv/bin/python. No imports from
the payload, network access, or changes to the installation. A package present
in a build environment is not proof that it was included by the freezer.
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import shutil
import stat
from email.parser import BytesParser
from email.policy import default
from pathlib import Path


def file_record(path):
    with path.open("rb") as stream:
        magic = stream.read(4)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "bytes": path.stat().st_size,
        "sha256": digest,
        "executable": bool(path.stat().st_mode & 0o111),
        "mach_o": magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
                            b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"),
    }


def inventory(root):
    files = {}
    links = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            target = os.readlink(path)
            if Path(target).is_absolute() or not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"External link: {name}")
            links[name] = target
        elif stat.S_ISREG(mode):
            files[name] = file_record(path)
        elif not stat.S_ISDIR(mode):
            raise ValueError(f"Unexpected file type: {name}")
    if not files:
        raise ValueError("Empty installation")
    return {
        "files": files,
        "links": links,
        "logical_bytes": sum(item["bytes"] for item in files.values()),
    }


def package_records(site, notices):
    packages = {}
    for info in sorted(site.glob("*.dist-info")):
        metadata = info / "METADATA"
        message = BytesParser(policy=default).parsebytes(metadata.read_bytes())
        record = {
            "name": message["Name"],
            "version": message["Version"],
            "license": message["License-Expression"] or message["License"],
            "license_classifiers": [
                value for value in message.get_all("Classifier", [])
                if value.startswith("License ::")
            ],
            "requires": message.get_all("Requires-Dist", []),
            "wheel_tags": BytesParser(policy=default).parsebytes(
                (info / "WHEEL").read_bytes()
            ).get_all("Tag", []),
            "metadata_sha256": file_record(metadata)["sha256"],
            "notices": {},
        }
        for path in sorted(info.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Unexpected metadata link: {path}")
            name = path.relative_to(info)
            if not path.is_file():
                continue
            if "licenses" not in name.parts and not path.name.upper().startswith(
                ("LICEN", "NOTICE", "COPYING", "COPYRIGHT", "THIRD_PARTY")
            ):
                continue
            record["notices"][name.as_posix()] = file_record(path)
            if notices:
                destination = notices / info.name / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        packages[info.name] = record
    if not packages:
        raise ValueError(f"No installed package records in {site}")
    return packages


def freezer_inputs(toc, environments):
    """Match PyInstaller Analysis records to wheel RECORD entries without importing code."""
    owners = {}
    for index, site in enumerate(environments, 1):
        for record in sorted(site.glob("*.dist-info/RECORD")):
            with record.open(encoding="utf-8", newline="") as stream:
                for row in csv.reader(stream):
                    key = (site / row[0]).resolve()
                    owners.setdefault(key, []).append(f"environment-{index}/{record.parent.name}")
    sources = {}
    for group in ast.literal_eval(toc.read_text(encoding="utf-8")):
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, tuple) or len(item) != 3:
                continue
            name, source, kind = item
            if kind == "SYMLINK" or not source:
                continue
            path = Path(source)
            if not path.is_absolute() or not path.is_file():
                continue
            sources[name] = {
                "kind": kind,
                "owners": owners.get(path.resolve(), []),
                "source_sha256": file_record(path)["sha256"],
            }
    if not sources:
        raise ValueError(f"No freezer inputs in {toc}")
    return {"analysis_sha256": file_record(toc)["sha256"], "inputs": sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("install", type=Path)
    parser.add_argument("output", type=Path, help="new private JSON file")
    parser.add_argument("--environment", action="append", type=Path, default=[],
                        help="site-packages directory, repeat for each environment")
    parser.add_argument("--notices", type=Path, help="new private evidence directory")
    parser.add_argument("--analysis", type=Path, action="append", default=[],
                        help="PyInstaller Analysis-00.toc, repeat for each executable")
    parser.add_argument("--external-models", type=Path, help="baseline model directory")
    args = parser.parse_args()
    root = args.install.resolve(strict=True)
    inputs = [root, *(site.resolve(strict=True) for site in args.environment)]
    if args.external_models:
        inputs.append(args.external_models.resolve(strict=True))
    for output in (args.output, args.notices):
        if output and (output.exists() or output.is_symlink() or
                       any(output.resolve().is_relative_to(folder) for folder in inputs)):
            parser.error("Outputs must be new and outside all inputs")
    report = inventory(root)
    report["freezer"] = {
        f"analysis-{index}": freezer_inputs(toc, args.environment)
        for index, toc in enumerate(args.analysis, 1)
    }
    if args.external_models:
        report["external_models"] = {
            name: file_record(args.external_models / name)
            for name in ("lama_fp32.onnx", "u2net.onnx")
        }
    if args.notices:
        args.notices.mkdir(mode=0o700)
    report["build_environments"] = {}
    for index, site in enumerate(args.environment, 1):
        label = f"environment-{index}"
        report["build_environments"][label] = package_records(
            site, args.notices / label if args.notices else None
        )
    contents = json.dumps(report, indent=2, sort_keys=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(contents + "\n")
    print(f"{len(report['files'])} files, {len(report['links'])} links, "
          f"{report['logical_bytes']:,} bytes")


if __name__ == "__main__":
    main()
