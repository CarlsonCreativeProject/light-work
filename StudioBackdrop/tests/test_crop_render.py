import numpy as np
import pytest
from StudioBackdrop.app.composition import Frame, transferable


def test_rotate_extend():
    rgb = np.full((80, 100, 3), 12000, np.uint16)
    mask = np.zeros(rgb.shape[:2], np.uint16)
    mask[30:55, :12] = 65535
    rgb[mask > 0, 0] = 62000
    assert np.array_equal(Frame.from_settings({}, rgb.shape).render(rgb, mask), rgb)
    recipe = dict(angle=25, left=24, right=24, top=32, bottom=32)
    f = Frame.from_settings(recipe, rgb.shape)
    assert f.angle == 25
    assert transferable(dict(frame_settings=recipe))['frame_settings'] == recipe
    out = f.render(rgb, mask)
    alpha = f.matte(mask)
    assert out.shape == (144, 148, 3)
    assert np.min(out) >= 11999
    assert np.max(out[alpha == 0, 0]) <= 12001
    assert np.count_nonzero(alpha) > 250
    assert np.where(alpha)[0].mean() < 60
    assert f.source_point(74, 72) == pytest.approx((50, 40))


@pytest.mark.parametrize("options", [dict(angle=float("nan")), dict(angle=25, left=50000),
                                    dict(angle=45, left=-95, top=-75, right=60, bottom=60)])
def test_bad_geometry(options):
    with pytest.raises(ValueError):
        Frame.from_settings(options, (80, 100))


def test_worker_rotated_master(tmp_path):
    import cv2
    import tifffile
    from studio_backdrop.color import srgb
    from StudioBackdrop.tests.test_worker import make_job
    from StudioBackdrop.app.worker import render
    rgb = np.full((128, 160, 3), 32000, np.uint16)
    rgb[30:99, 67:86] = (54000, 9000, 9000)
    profile = srgb()
    job = make_job(tmp_path, rgb, profile=profile)
    matte = tmp_path/"fg.png"
    cv2.imwrite(str(matte), (rgb[...,0] > 40000).astype(np.uint8)*255)
    result = render(dict(job, foreground_mask=str(matte), floor_start=.8,
                         backdrop_box=[0,0,159,127], frame_settings=dict(angle=7,left=20,bottom=22)),
                    tmp_path/"crop")
    assert result["exportable"]
    with tifffile.TiffFile(result["master"]) as tif:
        assert tif.pages[0].shape == (150,180,3)
        assert tif.pages[0].dtype == np.uint16
        assert tif.pages[0].tags[34675].value == profile
    assert tifffile.imread(result["alpha"]).shape == (150,180)


def test_no_streaks_in_long_margins():
    rng = np.random.default_rng(27)
    data = 30000 + rng.normal(0, 220, (600, 128, 3))
    frame = Frame.from_settings({"right": 480}, data.shape)
    rgb = frame.render(data.astype(np.uint16), np.zeros(data.shape[:2],np.uint16))
    assert rgb[:, -150:, 0].mean(axis=1).std() < 160


def test_corner_contact_only():
    with pytest.raises(ValueError, match="overlap"):
        Frame.from_settings(dict(angle=36.8699, left=-120, right=68, top=-20, bottom=-32), (100,100))
