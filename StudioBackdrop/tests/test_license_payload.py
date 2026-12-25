"""Check the three readable license resources and the freezer input boundary."""

from pathlib import Path

import pytest

from StudioBackdrop.packaging import release_inputs, verify_install


@pytest.fixture
def documents(tmp_path, monkeypatch):
    studio = tmp_path / "StudioBackdrop"
    engine = tmp_path / "Code-Only-Method/studio-backdrop"
    studio.mkdir()
    engine.mkdir(parents=True)
    monkeypatch.setattr(release_inputs, "STUDIO", studio)
    monkeypatch.setattr(release_inputs, "ENGINE", engine)
    app = tmp_path / "Light Work.app"
    resources = app / "Contents/Resources"
    for source, directory in release_inputs.license_resources():
        source.write_text(str(source.relative_to(tmp_path)))
        destination = resources / directory / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    return app


def test_readable_license_resources(documents):
    verify_install.verify_license_payload(documents)


@pytest.mark.parametrize("relative", [
    "Light-Work/LICENSE", "Engine/LICENSE", "THIRD-PARTY-NOTICES.md",
])
@pytest.mark.parametrize("failure", ["missing", "changed", "link"])
def test_reject_bad_resource(documents, relative, failure):
    path = documents / "Contents/Resources/Licenses" / relative
    if failure == "changed":
        path.write_text("different")
    else:
        path.unlink()
        if failure == "link":
            path.symlink_to(documents.parent / "LICENSE")
    with pytest.raises(ValueError):
        verify_install.verify_license_payload(documents)


def test_reject_swapped_licenses(documents):
    licenses = documents / "Contents/Resources/Licenses"
    first, second = licenses / "Light-Work/LICENSE", licenses / "Engine/LICENSE"
    a, b = first.read_bytes(), second.read_bytes()
    first.write_bytes(b)
    second.write_bytes(a)
    with pytest.raises(ValueError, match="mismatched license"):
        verify_install.verify_license_payload(documents)


@pytest.mark.parametrize("case", ["expected", "wrong-name", "wrong-type", "other", "vision"])
def test_only_exact_desktop_data_inputs(documents, case):
    output = documents.parent / "output"
    role = "vision" if case == "vision" else "desktop"
    name = "LightworkVision" if role == "vision" else "desktop"
    toc = output / "build" / name / "Analysis-00.toc"
    toc.parent.mkdir(parents=True)
    bridge = release_inputs.ENGINE / "src/studio_backdrop/vision_bridge.py"
    bridge.parent.mkdir(parents=True)
    bridge.touch()
    entries = [("vision_bridge", str(bridge), "PYMODULE")]
    for source, directory in release_inputs.license_resources():
        entries.append((f"{directory}/{source.name}", str(source), "DATA"))
    dest, src, kind = entries[1]
    if case == "wrong-name":
        entries[1] = ("Licenses/Engine/LICENSE", src, kind)
    elif case == "wrong-type":
        entries[1] = (dest, src, "BINARY")
    elif case == "other":
        extra = Path(src).with_name("extra.txt")
        extra.touch()
        entries[1] = (dest, str(extra), kind)
    toc.write_text(repr((entries,)))
    if case == "expected":
        release_inputs.verify_freezer_sources(output, role, name)
    else:
        with pytest.raises(ValueError, match="Unexpected"):
            release_inputs.verify_freezer_sources(output, role, name)
