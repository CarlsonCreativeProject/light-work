import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest
import tifffile

from StudioBackdrop.app.protocol import prepare_job, read_job


def session(tmp_path):
    root = tmp_path / str(uuid4())
    for directory in ("input", "incoming", "jobs"):
        (root / directory).mkdir(parents=True)
    return root


def fake_rendition(root, index, *, rotated=False):
    path = root / "input" / f"{index}.tif"
    pixels = np.arange(18, dtype=np.uint16).reshape(2, 3, 3)
    if rotated:
        pixels = np.rot90(pixels)
    tifffile.imwrite(path, pixels, photometric="rgb")
    return {
        "version": 1,
        "session_id": root.name,
        "catalog_id": str(root.parent / "Épreuve.lrcat"),
        "photo_id": f"copy-{index}",
        "copy_id": f"copy-{index}",
        "index": index,
        "source": str(root.parent / "Épreuve 1.CR3"),
        "input": str(path),
        "revision": 1,
    }


def publish_record(root, record):
    ready = root / "incoming" / f"{record['index']}.json"
    temp = ready.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    temp.replace(ready)
    return ready


def test_virtual_copies(tmp_path):
    root = session(tmp_path)
    (root / "incoming" / "2.tmp").write_text('{"version":1,')
    for index in (1, 0):
        prepare_job(publish_record(root, fake_rendition(root, index, rotated=index == 1)))
    jobs = sorted(
        [read_job(path) for path in (root / "jobs").glob("*.json")],
        key=lambda job: job["index"],
    )
    with pytest.raises(ValueError):
        prepare_job(root / "incoming" / "2.tmp")
    partial_ignored = not (root / "jobs" / "2.json").exists()
    assert len({j['photo_id'] for j in jobs}) == 2 and [j['index'] for j in jobs] == [0,1]
    assert all(j['source'] == jobs[0]['source'] for j in jobs) and partial_ignored
    assert len({job["copy_id"] for job in jobs}) == 2
    assert [tifffile.imread(job["input"]).shape[:2] for job in jobs] == [(2, 3), (3, 2)]
    for job in jobs:
        assert job["sha256"] == hashlib.sha256(Path(job["input"]).read_bytes()).hexdigest()


@pytest.mark.parametrize("change", ["version", "session_id", "index", "source", "input", "partial"])
def test_invalid_record(tmp_path, change):
    root = session(tmp_path)
    record = fake_rendition(root, 0)
    path = publish_record(root, record)
    if change == "partial":
        path.write_text('{"version":1,')
    else:
        record[change] = {
            "version": 2,
            "session_id": str(uuid4()),
            "index": 1,
            "source": "Épreuve 1.CR3",
            "input": str(root.parent / "0.tif"),
        }[change]
        path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_job(path)
    assert not list((root / "jobs").iterdir())


def test_tampered_input_and_immutable_job(tmp_path):
    root = session(tmp_path)
    record = fake_rendition(root, 0)
    raw = publish_record(root, record)
    job_path = prepare_job(raw)
    assert prepare_job(raw) == job_path
    data = job_path.read_bytes()
    record["photo_id"] = "replacement"
    with pytest.raises(ValueError):
        prepare_job(publish_record(root, record))
    assert job_path.read_bytes() == data
    Path(record["input"]).write_bytes(b"not the Lightroom rendering")
    with pytest.raises(ValueError):
        read_job(job_path)


@pytest.mark.parametrize(
    ("uuid_mode", "launcher_mode"),
    [
        ("available", "override"),
        ("available", "legacy_override"),
        ("available", "stale_legacy_override"),
        ("missing", "workspace"),
        ("collision", "override"),
        ("available", "packaged"),
        ("available", "macos_bundle"),
        ("available", "legacy_macos_bundle"),
        ("available", "windows_bundle"),
        ("available", "windows_workspace"),
    ],
)
def test_lightroom_selection_smoke(tmp_path, uuid_mode, launcher_mode):
    from lupa.lua51 import LuaRuntime

    physical_launch = launcher_mode in {"macos_bundle", "legacy_macos_bundle", "packaged"}
    if physical_launch and sys.platform == "win32":
        pytest.skip("macOS launch requires a POSIX shell and symlinks")
    temp = tmp_path
    native_id = "703b8c28-a220-47db-a710-078c4bafbaea"
    if uuid_mode == "collision":
        (temp / native_id).mkdir()
    source_plugin = Path(__file__).resolve().parents[1] / "Lightwork.lrplugin"
    workspace = temp / "Editor's Lightwork"
    plugin = workspace / "Lightwork.lrplugin"
    shutil.copytree(source_plugin, plugin)
    windows = launcher_mode.startswith("windows_")
    python = workspace / ".venv" / ("Scripts/python.exe" if windows else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    script = workspace / "app" / "desktop.py"
    script.parent.mkdir()
    script.touch()
    source = temp / "Épreuve 1.CR3"
    source.touch()
    launch = temp / "Lightwork"
    launch.touch()
    legacy_launch = temp / "Studio Backdrop custom launcher"
    if launcher_mode != "stale_legacy_override":
        legacy_launch.touch()
    packaged = plugin / "Lightwork"
    bundle_name = "Lightwork.app" if launcher_mode == "legacy_macos_bundle" else "Light Work.app"
    bundle_path = workspace / (
        "Lightwork/Lightwork.exe" if windows
        else f"{bundle_name}/Contents/MacOS/Lightwork"
    )
    if physical_launch:
        physical_app = temp / "Editor's real app" / bundle_name
        physical_launcher = physical_app / "Contents" / "MacOS" / "Lightwork"
        physical_launcher.parent.mkdir(parents=True)
        physical_launcher.write_text(
            "#!/bin/sh\nprintf '%s\\000' \"$0\" \"$@\"\nexit 37\n",
            encoding="utf-8",
        )
        physical_launcher.chmod(0o755)
        if launcher_mode == "packaged":
            packaged.symlink_to(physical_launcher)
        else:
            (workspace / bundle_name).symlink_to(physical_app, target_is_directory=True)
    elif launcher_mode == "windows_bundle":
        bundle_path.parent.mkdir(parents=True)
        bundle_path.touch()
    runtime = LuaRuntime(unpack_returned_tuples=True)
    globals_ = runtime.globals()
    globals_.pluginPath = str(plugin)
    globals_.tempPath = str(temp)
    globals_.sourcePath = str(source)
    globals_.launcherPath = str(launch) if launcher_mode == "override" else None
    globals_.legacyLauncherPath = str(legacy_launch) if launcher_mode not in {"workspace", "windows_workspace"} else None
    globals_.windows = windows
    globals_.parent = lambda path: str(Path(path).parent)
    globals_.uuidAvailable = uuid_mode != "missing"
    globals_.nativeId = native_id.upper()
    globals_.child = lambda parent, child: str(Path(parent) / child)

    def make_dir(path):
        try:
            Path(path).mkdir(parents=True)
        except FileExistsError:
            return True, False
        return True, True

    globals_.makeDir = make_dir
    globals_.move = lambda source, target: bool(Path(source).rename(target))
    globals_.fileType = lambda path: "file" if Path(path).is_file() else ("directory" if Path(path).is_dir() else None)
    runtime.execute("""
        package.path = pluginPath .. "/?.lua;" .. package.path
        _PLUGIN = { path = pluginPath }
        WIN_ENV = windows
        local seen, commands, tasks = {}, {}, {}
        local photo1 = { localIdentifier = 11 }
        local photo2 = { localIdentifier = 12 }
        local missing = { localIdentifier = 13 }
        function photo1:getRawMetadata(key) return key == "path" and sourcePath or true end
        photo2.getRawMetadata = photo1.getRawMetadata
        function missing:getRawMetadata(key) return key == "path" and sourcePath .. "-missing" or false end
        local catalog = {
            getTargetPhoto = function() return photo2 end,
            getTargetPhotos = function() return {photo1, photo2, missing} end,
            getPath = function() return child(tempPath, "Épreuve.lrcat") end,
        }
        local modules = {
            LrApplication = { activeCatalog = function() return catalog end },
            LrPathUtils = { child = child, parent = parent, getStandardFilePath = function(kind)
                assert(kind == "temp")
                return tempPath
            end },
            LrUUID = { generateUUID = function() return nativeId end },
            LrPrefs = { prefsForPlugin = function(id)
                if id == nil then return {launcherPath = launcherPath} end
                assert(id == "com.carlsoncreative.studiobackdrop")
                return {launcherPath = legacyLauncherPath}
            end },
            LrFileUtils = { createAllDirectories = makeDir, move = move, exists = fileType },
            LrDialogs = { message = function(_, message) error(message) end },
            LrTasks = {
                pcall = pcall,
                startAsyncTask = function(task) tasks[#tasks+1] = task end,
                execute = function(command) commands[#commands+1] = command; return 0 end,
            },
            LrExportSession = function(params)
                assert(#params.photosToExport == 1)
                local photoId = params.photosToExport[1].localIdentifier
                seen[#seen+1] = photoId
                local settings = params.exportSettings
                assert(settings.LR_format == "TIFF" and settings.LR_export_bitDepth == 16)
                assert(settings.LR_export_colorSpace == "ProPhotoRGB" and settings.LR_size_doConstrain == false)
                assert(settings.LR_outputSharpeningOn == false and settings.LR_useWatermark == false)
                return { renditions = function()
                    local rendition = { waitForRender = function()
                        local path = child(settings.LR_export_destinationPathPrefix, "rendered.tif")
                        local f = assert(io.open(path, "wb"))
                        f:write("render-" .. photoId)
                        f:close()
                        return true, path
                    end }
                    return ipairs({rendition})
                end }
            end,
        }
        function import(name)
            if name == "LrUUID" and not uuidAvailable then error("no LrUUID") end
            return assert(modules[name], name)
        end
        local info = dofile(child(pluginPath, "Info.lua"))
        dofile(child(pluginPath, info.LrLibraryMenuItems[1].file))
        tasks[1]()
        tasks[2]()
        assert(seen[1] == 12 and seen[2] == 11 and seen[3] == nil)
        launchCommand = commands[1]
    """)
    (manifest,) = temp.glob("*/session.json")
    root = manifest.parent
    expected = {
        "override": [str(launch)],
        "legacy_override": [str(legacy_launch)],
        "stale_legacy_override": [str(python), str(script)],
        "packaged": [str(packaged)],
        "workspace": [str(python), str(script)],
        "windows_workspace": [str(python), str(script)],
        "macos_bundle": [str(bundle_path)],
        "legacy_macos_bundle": [str(bundle_path)],
        "windows_bundle": [str(bundle_path)],
    }[launcher_mode]
    if physical_launch:
        assert shlex.split(globals_.launchCommand) == [
            "/bin/zsh", "-fc", 'exec "${1:A}" "${@:2}"', "lightwork-launch",
            *expected, "--session", str(root),
        ]
        if Path("/bin/zsh").is_file():
            process = subprocess.run(
                ["/bin/sh", "-c", globals_.launchCommand], check=False, capture_output=True,
            )
            assert process.returncode == 37, process.stderr
            assert process.stdout.decode().split("\0") == [
                str(physical_launcher.resolve()), "--session", str(root), "",
            ]
    elif windows:
        command = " ".join(f'"{arg}"' for arg in expected)
        assert globals_.launchCommand == f'"{command} --session "{root}""'
    else:
        assert shlex.split(globals_.launchCommand) == [*expected, "--session", str(root)]
    session_id = UUID(root.name)
    assert str(session_id) == root.name
    if uuid_mode == "available":
        assert root.name == native_id
    else:
        assert session_id.version == 4
        assert root.name != native_id
    load = lambda path: json.loads((root / path).read_text(encoding="utf-8"))
    assert [job["photo_id"] for job in load("session.json")["selection"]] == ["11", "12", "13"]
    assert load("session.json")["active_index"] == 1
    assert load("session.json")["background_default"] == "cleanup"
    assert "background_settings" not in load("incoming/0.json")
    assert load("incoming/0.json")["source"] == str(source)
    assert load("incoming/1.json")["copy_id"] == "12"
    assert (root / "input/0.tif").read_text() == "render-11"
    assert not (root / "incoming/2.json").exists()
    assert load("failures/2.json")["photo_id"] == "13"
    assert load("done.json")["failures"] == 1
