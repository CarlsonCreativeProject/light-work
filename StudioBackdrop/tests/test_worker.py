import hashlib
import json
from pathlib import Path
from uuid import uuid4

import cv2 as cv
import imagecodecs
import numpy as np
import pytest
import tifffile
from studio_backdrop import image_io

from StudioBackdrop.app.protocol import prepare_job, read_job


@pytest.fixture
def rotated_scene():
    # The wide-gamut scene from the engine's portable manual-mask test.
    y, x = np.mgrid[:220, :270]
    foreground = ((x - 127) / 20) ** 2 + ((y - 98) / 40) ** 2 < 1
    shadow = (y > 170) & (y < 185) & (x > 110) & (x < 200)
    rgb = np.full((220, 270, 3), 43828, np.uint16)
    rgb[foreground] = [60531, 18642, 25739]
    rgb[shadow] = 34703
    return rgb, foreground, shadow


def make_job(tmp_path, rgb, *, profile, orientation=6, pages=1, volumetric=False):
    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    (root / "incoming").mkdir()
    rendition = root / "input" / "0.tif"
    with tifffile.TiffWriter(rendition) as writer:
        for _ in range(pages):
            writer.write(
                np.rot90(rgb, axes=(-3, -2)),
                photometric="rgb",
                iccprofile=profile,
                metadata=None,
                volumetric=volumetric,
                extratags=[(274, "H", 1, orientation, False)],
            )
    incoming = root / "incoming" / "0.json"
    incoming.write_text(
        json.dumps(
            {
                "version": 1,
                "session_id": root.name,
                "catalog_id": "Studio",
                "photo_id": "42",
                "copy_id": "42",
                "index": 0,
                "source": str(tmp_path / "Épreuve.CR3"),
                "input": str(rendition),
                "revision": 1,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return read_job(prepare_job(incoming))


def test_master(tmp_path, rotated_scene, monkeypatch):
    from StudioBackdrop.app.worker import render

    rgb, fg, shadow = rotated_scene
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    for key, selection in (("foreground_mask", fg), ("shadow_mask", shadow)):
        path = tmp_path / f"{key}.png"
        path.write_bytes(
            cv.imencode(".png", selection.astype(np.uint8) * 255)[1].tobytes()
        )
        job[key] = str(path)
    job.update(floor_start=0.7, backdrop_box=[0, 0, 269, 219])
    monkeypatch.chdir(tmp_path)
    attempt = tmp_path / "attempt"
    stages = {}
    rendered = render(job, attempt, stage_callback=stages.__setitem__)
    source = image_io.read(job["input"])
    result = image_io.read(rendered["master"])
    with tifffile.TiffFile(rendered["master"]) as master:
        (page,) = master.pages
        compression = page.compression
        assert page.shape == (220, 270, 3)
        assert page.tags.get(274) is None or page.tags[274].value == 1
    assert result.rgb.dtype == np.uint16 and result.icc == source.icc
    assert np.array_equal(result.rgb[fg], source.rgb[fg]) and compression == 1
    assert int(result.rgb[177, 156, 1]) < int(result.rgb[191, 156, 1]) - 4000
    assert rendered["revision"] == 1 and rendered["photo_id"] == "42"
    assert rendered["sha256"] == job["sha256"]
    assert rendered["approved_master_sha256"] == hashlib.sha256(Path(rendered["master"]).read_bytes()).hexdigest()
    alpha = image_io.mask(rendered["alpha"], fg.shape)
    assert np.array_equal(alpha, fg)
    metrics = json.loads(Path(rendered["diagnostics"]).read_text(encoding="utf-8"))
    assert metrics["sweep"]["method"] == "manual"
    assert list(stages) == [
        "decode",
        "matte",
        "boundary",
        "repair",
        "grain",
        "composite",
        "write_verify",
        "diagnostics",
    ]
    assert stages == metrics["timings"]
    assert rendered["warnings"] == [] and rendered["timings"] == metrics["timings"]
    before = Path(rendered["master"]).read_bytes()
    with pytest.raises(FileExistsError):
        render(job, attempt)
    assert Path(rendered["master"]).read_bytes() == before


@pytest.mark.parametrize("orientation", [1, 6])
def test_original_only_keeps_lightroom_pixels_and_supports_later_edits(
    tmp_path, rotated_scene, monkeypatch, orientation,
):
    from StudioBackdrop.app import worker
    from StudioBackdrop.app.history import update_job
    from StudioBackdrop.app.quick_render import _render_input_signature, render_revision
    from StudioBackdrop.app.repairs import ERASER

    rgb, subject, _ = rotated_scene
    profile = imagecodecs.cms_profile("adobergb")
    transfer = np.rot90(rgb, -1) if orientation == 1 else rgb
    job = make_job(tmp_path, transfer, profile=profile, orientation=orientation)
    mask = tmp_path / "subject.png"
    assert cv.imwrite(str(mask), subject.astype(np.uint8) * 255)
    job.update(original_only=True, foreground_mask=str(mask), background_settings={"mode": "cleanup"})
    monkeypatch.setattr(worker.pipeline, "process", lambda *_a, **_kw: pytest.fail("Automatic cleanup ran"))

    staged = {}
    initial = render_revision(job, tmp_path / "original", staged.__setitem__)
    assert initial["original_only"] and initial["exportable"] and not initial["warnings"]
    assert initial["timings"] == staged
    if orientation == 1:
        assert initial["master"] == job["input"]
        assert initial["approved_master_sha256"] == job["sha256"]
        assert not (tmp_path / "original" / "master.tif").exists()
    else:
        assert initial["master"] != job["input"]
    original = image_io.read(initial["master"])
    assert original.icc == profile
    np.testing.assert_array_equal(original.rgb, rgb)
    np.testing.assert_array_equal(tifffile.imread(initial["alpha"]), subject.astype(np.uint16) * 65535)
    assert initial["local_base"]["plate"] == initial["local_base"]["original"] == initial["master"]
    automatic = {key: value for key, value in job.items() if key != "original_only"}
    assert initial["render_input_signature"] != _render_input_signature(automatic)

    stroke = {"points": [[150, 179]], "radius": 20, "strength": 100, "softness": 0}
    smooth = {"kind": "smooth_background", "smooth_algorithm": 2, "adaptive_smooth": True,
              "strokes": [stroke]}
    lasso = {"kind": "lasso", "points": [[120, 160], [180, 160], [180, 200], [120, 200]],
             "combine": "add", "lasso_version": 2, "antialias": True, "feather": 0}
    eraser = {"kind": ERASER, "strokes": [{**stroke, "radius": 30}]}
    monkeypatch.setattr(worker, "render", lambda *_a, **_kw: pytest.fail("Retouch lost the original-only base"))

    def apply(index, edits, previous):
        revision = update_job({**job, "revision": index}, edits)
        return render_revision(revision, tmp_path / f"revision-{index}", None, previous)

    smoothed = apply(2, [smooth], initial)
    pixels = tifffile.imread(smoothed["master"])
    assert not np.array_equal(pixels, rgb)
    np.testing.assert_array_equal(pixels[subject], rgb[subject])

    selected = apply(3, [smooth, lasso], smoothed)
    assert tifffile.imread(selected["alpha"])[179, 150] == 65535
    np.testing.assert_array_equal(tifffile.imread(selected["master"]), pixels)

    restored = apply(4, [smooth, lasso, eraser], selected)
    np.testing.assert_array_equal(tifffile.imread(restored["master"]), rgb)
    undone = apply(5, [smooth, lasso], restored)
    np.testing.assert_array_equal(tifffile.imread(undone["master"]), pixels)
    assert image_io.read(undone["master"]).icc == profile
    assert hashlib.sha256(Path(job["input"]).read_bytes()).hexdigest() == job["sha256"]


@pytest.mark.parametrize("selector_available", [True, False])
def test_original_only_uses_subject_analysis_without_requiring_cleanup(
    tmp_path, rotated_scene, monkeypatch, selector_available
):
    from StudioBackdrop.app import studio_select, worker
    from StudioBackdrop.app.quick_render import render_revision

    rgb, subject, _ = rotated_scene
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    job["original_only"] = True

    def identity():
        if not selector_available:
            raise ValueError("Test model unavailable")
        return ("test selector",)

    def infer(proxy, provider, metrics):
        assert proxy.shape == rgb.shape and provider == ("test selector",)
        return subject.astype(np.float32)

    monkeypatch.setattr(studio_select, "identity", identity)
    monkeypatch.setattr(studio_select, "infer", infer)
    monkeypatch.setattr(worker.pipeline, "process", lambda *_a, **_kw: pytest.fail("Automatic cleanup ran"))
    rendered = render_revision(job, tmp_path / "original", None)

    assert rendered["exportable"]
    assert bool(rendered["warnings"]) != selector_available
    np.testing.assert_array_equal(tifffile.imread(rendered["master"]), rgb)
    alpha = tifffile.imread(rendered["alpha"])
    np.testing.assert_array_equal(alpha, subject.astype(np.uint16) * (65535 if selector_available else 0))


def test_distinct_stopped_photos_keep_separate_previews_masks_edits_and_exports(
    tmp_path, rotated_scene, monkeypatch,
):
    from StudioBackdrop.app import delivery, quick_render, worker
    from StudioBackdrop.app.history import update_job

    first_rgb, first_subject, _ = rotated_scene
    second_rgb = np.ascontiguousarray(np.fliplr(first_rgb)[..., ::-1])
    second_subject = np.ascontiguousarray(np.fliplr(first_subject))
    profile = imagecodecs.cms_profile("adobergb")
    first = make_job(tmp_path, np.rot90(first_rgb, -1), profile=profile, orientation=1)
    input_dir = Path(first["input"]).parent
    second_path = input_dir / "1.tif"
    tifffile.imwrite(second_path, second_rgb, photometric="rgb", iccprofile=profile)
    second = {**first, "photo_id": "43", "copy_id": "43", "index": 1,
              "source": str(tmp_path / "Second.CR3"), "input": str(second_path)}
    second.pop("sha256")
    handoff = input_dir.parent / "incoming/1.json"
    handoff.write_text(json.dumps(second), encoding="utf-8")
    second = read_job(prepare_job(handoff, expected=second))

    monkeypatch.setattr(worker.pipeline, "process", lambda *_a, **_kw: pytest.fail("Automatic cleanup ran"))
    originals = []
    for job, rgb, subject in ((first, first_rgb, first_subject), (second, second_rgb, second_subject)):
        source = Path(job["source"])
        source.write_bytes(b"fixture source")
        mask = tmp_path / f"subject-{job['photo_id']}.png"
        assert cv.imwrite(str(mask), subject.astype(np.uint8) * 255)
        job.update(original_only=True, foreground_mask=str(mask))
        attempt = tmp_path / job["photo_id"] / "original"
        result = quick_render.render_revision(job, attempt, None)
        assert result["master"] == job["input"]
        originals.append((job, rgb, subject, attempt, result))

    for job, rgb, subject, attempt, result in originals:
        for entry in result["local_base"]["pyramid"].values():
            np.testing.assert_array_equal(tifffile.imread(entry["preview"]), rgb)
            np.testing.assert_array_equal(
                cv.imread(entry["preview_mask"], cv.IMREAD_UNCHANGED), subject.astype(np.uint16) * 65535,
            )
            assert all(Path(path).parent == attempt for path in entry.values())
        assert quick_render._base_available(result["local_base"])
        exported = delivery.publish(result, Path(result["master"]))
        np.testing.assert_array_equal(tifffile.imread(exported), rgb)
        assert image_io.read(exported).icc == profile
        assert hashlib.sha256(Path(job["input"]).read_bytes()).hexdigest() == job["sha256"]
    assert set(path.name for path in input_dir.iterdir()) == {"0.tif", "1.tif"}

    lasso = {"kind": "lasso", "points": [[120, 160], [180, 160], [180, 200], [120, 200]],
             "combine": "add", "lasso_version": 2, "antialias": True, "feather": 0}
    cold_job = update_job({**first, "revision": 2}, [lasso])
    cold = quick_render.render_revision(cold_job, tmp_path / "cold" / "result", None)
    assert Path(cold["local_base"]["pyramid"]["1024"]["preview"]).parent == tmp_path / "cold" / "analysis"
    np.testing.assert_array_equal(tifffile.imread(cold["local_preview"]["preview"]), first_rgb)
    assert set(path.name for path in input_dir.iterdir()) == {"0.tif", "1.tif"}

    monkeypatch.setattr(worker, "render", lambda *_a, **_kw: pytest.fail("Lost the per-photo analysis base"))
    for job, rgb, _, attempt, result in originals:
        edited = quick_render.render_revision(
            update_job({**job, "revision": 2}, [lasso]), attempt.parent / "lasso", None, result,
        )
        np.testing.assert_array_equal(tifffile.imread(edited["master"]), rgb)
        np.testing.assert_array_equal(tifffile.imread(edited["local_preview"]["preview"]), rgb)
        np.testing.assert_array_equal(cv.imread(edited["local_preview"]["preview_mask"], cv.IMREAD_UNCHANGED),
                                      tifffile.imread(edited["alpha"]))


@pytest.mark.parametrize(
    "damage", ["untagged", "8-bit", "multipage", "orientation", "hash"]
)
def test_rejects_invalid_rendition(tmp_path, rotated_scene, damage):
    from StudioBackdrop.app.worker import render

    rgb, _, _ = rotated_scene
    job = make_job(
        tmp_path,
        rgb.astype(np.uint8) if damage == "8-bit" else rgb,
        profile=None if damage == "untagged" else imagecodecs.cms_profile("adobergb"),
        orientation=9 if damage == "orientation" else 6,
        pages=2 if damage == "multipage" else 1,
    )
    if damage == "hash":
        with Path(job["input"]).open("ab") as file:
            file.write(b"changed since publication")
    attempt = tmp_path / "attempt"
    with pytest.raises(ValueError):
        render(job, attempt)
    assert not (attempt / "master.tif").exists()


def test_rejects_volume_before_engine_decode(tmp_path, monkeypatch):
    from StudioBackdrop.app import worker

    job = make_job(
        tmp_path,
        np.zeros((2, 70, 90, 3), dtype=np.uint16),
        profile=imagecodecs.cms_profile("adobergb"),
        volumetric=True,
    )
    with tifffile.TiffFile(job["input"]) as tiff:
        (page,) = tiff.pages
        assert page.imagedepth == 2

    def fail_if_called(*args):
        pytest.fail("Volumetric input reached the rendering engine")

    monkeypatch.setattr(worker.pipeline, "process", fail_if_called)
    with pytest.raises(ValueError):
        worker.render(job, tmp_path / "attempt")


def test_worker_disables_telemetry_before_pipeline(
    tmp_path, rotated_scene, monkeypatch
):
    import onnxruntime

    from StudioBackdrop.app import worker

    rgb, _, _ = rotated_scene
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    telemetry_disabled = False

    def disable_telemetry():
        nonlocal telemetry_disabled
        telemetry_disabled = True

    class PipelineReached(Exception):
        pass

    def process(*args):
        assert telemetry_disabled
        raise PipelineReached

    monkeypatch.setattr(onnxruntime, "disable_telemetry_events", disable_telemetry)
    monkeypatch.setattr(worker.pipeline, "process", process)
    with pytest.raises(PipelineReached):
        worker.render(job, tmp_path / "attempt")


def test_no_portrait_keeps_original_local_retouch_base(tmp_path, rotated_scene, monkeypatch):
    from StudioBackdrop.app import worker, studio_select

    rgb = rotated_scene[0]
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))

    def empty(proxy, provider, metrics):
        metrics["studio_select"] = dict(no_subject=True, incomplete=True)
        return np.zeros(proxy.shape[:2], np.float32)

    monkeypatch.setattr(studio_select, "identity", lambda: "test")
    monkeypatch.setattr(studio_select, "infer", empty)
    result = worker.render(job, tmp_path / "render", cache_plate=True)
    for name in [result["master"], *result["local_files"].values()]:
        np.testing.assert_array_equal(tifffile.imread(name), rgb)
    assert not result["analysis"]["checks_complete"]
    assert any("skipped" in warning for warning in result["warnings"])
    assert not tifffile.imread(result["native_masks"]["subject"]).any()
