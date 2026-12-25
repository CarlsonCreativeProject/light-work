"""Check product clearances and provision isolated macOS build environments offline."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

TARGET = "macos-arm64"
STUDIO = Path(__file__).resolve().parents[1]
ENGINE = STUDIO.parent / "Code-Only-Method/studio-backdrop"
if __name__ == "__main__":
    # The bootstrap runs with -I -S and has no access to developer packages.
    sys.path.insert(0, str(STUDIO.parent))
from StudioBackdrop.app import models
from StudioBackdrop.app.version import check_plugin_info


def lama_identity():
    """Read the same literal as Remove without importing its native dependencies."""
    module = ast.parse((STUDIO / "app/general_remove.py").read_text())
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "LAMA" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Release blocked. Missing Remove model identity.")


LAMA = lama_identity()


def require_clearance(item, name):
    approval = item.get("redistribution", {})
    evidence = approval.get("evidence")
    if approval.get("cleared") is not True or not isinstance(evidence, str) or not evidence.strip():
        raise ValueError(f"Release blocked. Redistribution clearance missing for {name}.")


def verify_engine(artifact):
    """Require the reviewed engine file hashes to match the actual import tree."""
    expected = json.loads(artifact.read_text())
    actual = {}
    source = ENGINE / "src"
    if source.is_symlink() or source.resolve() != source:
        raise ValueError("Unexpected engine source root.")
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected engine source link: {path.name}")
        if path.is_file() and "__pycache__" not in path.parts:
            actual[path.relative_to(ENGINE).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not actual or expected != actual:
        raise ValueError("Release blocked. Engine source differs from reviewed inputs.")


def verify_notices(lock, directory):
    notices = lock.get("notices")
    if not isinstance(notices, dict) or not notices:
        raise ValueError("Release blocked. No reviewed distribution notices.")
    for filename, digest in notices.items():
        path = directory / models._filename(filename)
        if (not filename.endswith(".txt") or path.is_symlink() or not path.is_file()
                or not path.stat().st_size or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError(f"Missing or invalid reviewed notice: {filename}")


def verified_inputs(manifest, artifacts):
    """Keep the legacy core gate and check the complete Studio Select product."""
    models.base_build_files(
        manifest, platform=TARGET, root=ENGINE / "models", artifact_root=artifacts,
        helper_packs=("vision",),
    )
    selector = manifest["studio_select"]
    require_clearance(selector, "Studio Select")
    if set(selector["packs"]) != {"pose", "portrait", "vision"}:
        raise ValueError("Release blocked. Unexpected selector inventory.")
    required = []
    for name in selector["packs"]:
        pack = manifest["packs"][name]
        required.extend(pack["releases"][pack["default"]])
    lama = manifest.get("lama", {})
    if any(lama.get(key) != value for key, value in LAMA.items()):
        raise ValueError("Release blocked. Missing pinned LaMa inventory.")
    required.append(lama)
    for item in required:
        name = models._filename(item["filename"])
        require_clearance(item, name)
        if not models._verified(ENGINE / "models" / name, item):
            raise ValueError(f"Release blocked. Invalid model: {name}")

    # A build lock must declare all transitive wheels and the relocatable Python
    # archive. Each runtime also needs its own pinned PyInstaller toolchain.
    lock = manifest.get("build", {}).get(TARGET)
    if not lock:
        raise ValueError("Release blocked. No reviewed macOS build lock.")
    verify_notices(lock, artifacts)
    components = [*manifest["dependencies"], manifest["packs"]["vision"]["helper"]]
    for item in lock["additional"]:
        models._verify_build_component(item, TARGET, artifacts)
        components.append(item)
    files = {}
    for item in components:
        require_clearance(item, item["name"])
        for filename, digest in item["hashes"][TARGET].items():
            if filename in files:
                raise ValueError(f"Duplicate artifact: {filename}")
            files[filename] = digest
    python = lock["python"]
    interpreter, = (item for item in components if item["name"] == "Python")
    if python not in interpreter["hashes"][TARGET] or not python.endswith(".tar.gz"):
        raise ValueError("Missing verified Python archive.")
    wheels = {}
    for role in ("desktop", "vision"):
        names = lock[role]
        if len(names) != len(set(names)) or not all(
            name in files and re.fullmatch(r"[a-zA-Z0-9_.+-]+\.whl", name) for name in names
        ):
            raise ValueError(f"Unverified {role} wheels.")
        prefixes = {name.split("-", 1)[0].lower() for name in names}
        if not {"pip", "pyinstaller", "pyinstaller_hooks_contrib"} <= prefixes:
            raise ValueError(f"Incomplete {role} build toolchain.")
        if len(names) != len(prefixes):
            raise ValueError(f"Duplicate {role} wheel names.")
        wheels[role] = {name: files[name] for name in names}
    covered = {python, *wheels["desktop"], *wheels["vision"]}
    # The local engine is imported from the reviewed source tree by desktop.spec.
    # Its pinned source artifact must be verified but is not installed by pip.
    engine, = (item for item in components if item["name"] == "studio-backdrop")
    source, = engine["hashes"][TARGET]
    verify_engine(artifacts / source)
    covered.add(source)
    if set(files) != covered:
        raise ValueError("Unassigned release artifact.")
    for item in components:
        if item["name"] in {"Python", "studio-backdrop"}:
            continue
        normalized = re.sub(r"[-_.]+", "_", item["name"]).lower()
        pins = item["hashes"][TARGET]
        for name in pins:
            parts = name.lower().split("-")
            if parts[:2] != [normalized, item["version"].lower()]:
                raise ValueError(f"Wrong name or version: {name}")
    desktop = {name.lower().split("-", 1)[0] for name in wheels["desktop"]}
    vision = {name.lower().split("-", 1)[0] for name in wheels["vision"]}
    desktop_required = {
        re.sub(r"[-_.]+", "_", item["name"]).lower()
        for item in manifest["dependencies"] if item["name"] not in {"Python", "studio-backdrop"}
    }
    if not desktop_required <= desktop or {"mediapipe", "opencv_contrib_python"} & desktop:
        raise ValueError("Incorrect desktop wheel set.")
    if not {"mediapipe", "opencv_contrib_python", "numpy"} <= vision or "opencv_contrib_python_headless" in vision:
        raise ValueError("Incorrect detector wheel set.")
    return python, wheels


def check_release_environment():
    """Reject direct spec invocations using a developer interpreter."""
    root = Path(os.environ["STUDIO_RELEASE_ROOT"]).resolve(strict=True)
    if (Path(sys.prefix).resolve() != root / "desktop"
            or Path(sys.base_prefix).resolve() != root / "runtime"
            or Path(sys.executable) != root / "desktop/bin/python"):
        raise ValueError("Release blocked. Expected the provisioned desktop interpreter.")
    verified_inputs(models.load_components(), Path(os.environ["STUDIO_RELEASE_ARTIFACTS"]))


def license_resources():
    """Source files and their distinct, readable macOS bundle destinations."""
    return (
        (STUDIO.parent / "LICENSE", "Licenses/Light-Work"),
        (ENGINE / "LICENSE", "Licenses/Engine"),
        (STUDIO.parent / "THIRD-PARTY-NOTICES.md", "Licenses"),
    )


def verify_freezer_sources(output, role, name):
    """Reject a freezer that picked up ambient libraries or the other runtime."""
    allowed = [output / role, output / "runtime", ENGINE / "src"]
    if role == "desktop":
        allowed.extend([STUDIO / "app", STUDIO / "packaging", ENGINE / "models"])
    else:
        allowed.extend(output.glob("vision-stage.*"))
    toc = output / "build" / name / "Analysis-00.toc"
    standard_library = toc.with_name("base_library.zip")
    license_data = {
        (f"{directory}/{path.name}", str(path), "DATA")
        for path, directory in license_resources()
    } if role == "desktop" else set()
    seen = set()
    for group in ast.literal_eval(toc.read_text()):
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, tuple) or len(item) != 3 or item[2] == "SYMLINK" or not item[1]:
                continue
            path = Path(item[1])
            if not path.is_absolute():
                continue
            if (item == ("base_library.zip", str(standard_library), "DATA")
                    and not path.is_symlink() and path.is_file()):
                continue
            if (item in license_data and path.is_file()
                    and path.resolve(strict=True) == path):
                continue
            path = path.resolve(strict=True)
            if not any(path.is_relative_to(root) for root in allowed):
                raise ValueError(f"Unexpected {role} freezer input: {path}")
            seen.add(path)
    required = ENGINE / "src/studio_backdrop/vision_bridge.py"
    if required not in seen:
        raise ValueError(f"Missing {role} detector bridge.")


def install_wheels(python, artifacts, wheels, destination, environment):
    for name in wheels:
        models._filename(name)
    subprocess.run([python, "-I", "-B", "-m", "venv", "--without-pip", destination],
                   env=environment, check=True)
    interpreter = destination / "bin/python"
    pip = next(path for path in wheels if path.lower().startswith("pip-"))
    requirements = destination / "requirements.lock"
    # Direct URL requirements embed the local artifact path in dist-info.
    # Use the verified wheel names and versions with an offline wheel directory.
    requirements.write_text("".join(
        f"{name.split('-')[0]}=={name.split('-')[1]} --hash=sha256:{digest}\n"
        for name, digest in wheels.items()
    ))
    # Bootstrap pip from its verified wheel without invoking ensurepip or
    # searching any external index. Do not inherit developer configuration.
    bootstrap = (
        "import runpy,sys\n"
        "sys.path.insert(0,sys.argv.pop(1))\n"
        "runpy.run_module('pip',run_name='__main__')"
    )
    # Pip ranks compatible tags before checking hashes. Limit discovery to the
    # exact files locked for this role, even when other builds share the cache.
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        links = Path(temporary)
        for name, digest in wheels.items():
            source = artifacts / name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Expected a regular wheel file: {name}")
            staged = links / name
            with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), "rb") as wheel:
                with staged.open("xb") as copy:
                    shutil.copyfileobj(wheel, copy)
            # Pip executes from the staged bootstrap wheel before checking hashes.
            with staged.open("rb") as wheel:
                if hashlib.file_digest(wheel, "sha256").hexdigest() != digest:
                    label = "bootstrap pip wheel" if name == pip else name
                    raise ValueError(f"Invalid {label} SHA-256.")
        subprocess.run([
            interpreter, "-I", "-B", "-c", bootstrap, links / pip,
            "--isolated", "--disable-pip-version-check", "install",
            "--no-index", "--find-links", links, "--no-cache-dir", "--only-binary=:all:",
            "--require-hashes", "--no-deps", "-r", requirements,
        ], env=environment, check=True)
    subprocess.run([interpreter, "-I", "-B", "-m", "pip", "--disable-pip-version-check", "check"],
                   env=environment, check=True)


def provision(artifacts, destination):
    artifacts = artifacts.resolve(strict=True)
    archive, wheels = verified_inputs(models.load_components(), artifacts)
    check_plugin_info(STUDIO / "Lightwork.lrplugin/Info.lua")
    if destination.is_symlink():
        raise ValueError("Release output cannot be a symlink.")
    destination = destination.resolve()
    if destination.is_relative_to(STUDIO.parent) or destination.is_relative_to(artifacts):
        raise ValueError("Release output must be outside the project and artifact directories.")
    destination.mkdir(mode=0o700)
    environment = {"HOME": str(destination), "PATH": "/usr/bin:/bin",
                   "PIP_CONFIG_FILE": os.devnull}
    runtime = destination / "runtime"
    with tarfile.open(artifacts / archive, "r:gz") as source:
        source.extractall(runtime, filter="data")
    python = runtime / "bin/python3.12"
    if not python.resolve(strict=True).is_relative_to(runtime):
        raise ValueError("Invalid external Python interpreter.")
    for role, pins in wheels.items():
        install_wheels(python, artifacts, pins, destination / role, environment)


def build(artifacts, output):
    """Freeze only with the two environments freshly provisioned in this run."""
    artifacts = artifacts.resolve(strict=True)
    provision(artifacts, output)
    output = output.resolve()
    install = output / "install"
    desktop = output / "desktop/bin/python"
    vision = output / "vision/bin/python"
    environment = {
        "HOME": str(output), "PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(ENGINE / "src"), "PYINSTALLER_CONFIG_DIR": str(output / "cache"),
        "PYTHONPYCACHEPREFIX": str(output / "pycache"), "STUDIO_BUILD_MODE": "release",
        "STUDIO_RELEASE_ROOT": str(output), "STUDIO_RELEASE_ARTIFACTS": str(artifacts),
    }
    subprocess.run([
        desktop, "-m", "PyInstaller", "--noconfirm", "--distpath", install,
        "--workpath", output / "build", STUDIO / "packaging/desktop.spec",
    ], check=True, env=environment, cwd=STUDIO.parent)
    verify_freezer_sources(output, "desktop", "desktop")
    subprocess.run([
        "/bin/bash", STUDIO / "packaging/vision.sh", output, vision,
    ], check=True, env=environment, cwd=STUDIO.parent)
    verify_freezer_sources(output, "vision", "LightworkVision")

    plugin = install / "Lightwork.lrplugin"
    plugin.mkdir()
    for name in ("Info", "Import", "Render", "Resume", "SessionHost", "Start"):
        shutil.copyfile(STUDIO / "Lightwork.lrplugin" / f"{name}.lua", plugin / f"{name}.lua")
    manifest = models.load_components()
    (install / "models").mkdir()
    for name in manifest["studio_select"]["packs"]:
        pack = manifest["packs"][name]
        for item in pack["releases"][pack["default"]]:
            file = models._filename(item["filename"])
            shutil.copyfile(ENGINE / "models" / file, install / "models" / file)
    notices = install / "Notices"
    notices.mkdir()
    for name in manifest["build"][TARGET]["notices"]:
        shutil.copyfile(artifacts / name, notices / name)
    subprocess.run([
        desktop, "-B", "-m", "StudioBackdrop.packaging.verify_install",
        install, output / "fingerprint.json", "--release",
    ], check=True, env=environment, cwd=STUDIO.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    try:
        (build if args.build else provision)(args.artifacts, args.destination)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
