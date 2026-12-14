"""Camera calibration.

Lens distortion, flat field, scale – from synthetic pictures with a known lens.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from qc import calibration as C
from qc.inspection import merge_still, resting

W, H = 640, 480
K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
DIST = np.array([-0.25, 0.08, 0.0, 0.0, 0.0])  # strong barrel distortion, like a cheap webcam lens
SQ = 25.0


def board_view(rvec, tvec, dist=DIST) -> np.ndarray:
    """Picture of the printed board (9 × 6 inner corners, 25 mm squares) through the lens."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    pts = np.stack([xx.ravel(), yy.ravel()], 1).reshape(-1, 1, 2)
    norm = C.undistort_points(pts, K, dist)  # pixel → ideal ray
    r, _ = cv2.Rodrigues(np.asarray(rvec, np.float64))
    m = np.column_stack([r[:, 0], r[:, 1], np.asarray(tvec, np.float64)])
    # ray ∩ board plane
    plane = np.linalg.solve(m, np.column_stack([norm, np.ones(len(norm))]).T).T
    x, y = plane[:, 0] / plane[:, 2], plane[:, 1] / plane[:, 2]
    inside = (x > -SQ) & (x < 9 * SQ) & (y > -SQ) & (y < 6 * SQ)
    paper = (x > -SQ - 15) & (x < 9 * SQ + 15) & (y > -SQ - 15) & (y < 6 * SQ + 15)
    black = inside & ((np.floor(x / SQ) + np.floor(y / SQ)) % 2 == 0)
    img = np.where(black, 20.0, np.where(paper, 230.0, 90.0)).reshape(H, W)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def poses(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        rvec = rng.uniform(-0.35, 0.35, 3) * np.array([1, 1, 0.5])
        # spread over the whole picture, corners included (as the setup page asks for)
        tvec = np.array(
            [-112 + rng.uniform(-260, 260), -62 + rng.uniform(-190, 190), 480 + 40 * (i % 3)]
        )
        yield rvec, tvec


@pytest.fixture(scope="module")
def lens() -> C.LensModel:
    session = C.CalibrationSession()
    for rvec, tvec in poses(24):
        session.add(board_view(rvec, tvec))
    assert len(session.views) >= C.MIN_VIEWS
    return C.lens_from_views(session.views, (W, H))


def test_lens_model_matches_the_real_lens(lens):
    """Over the whole picture.

    Where the calibrated model and the true lens send each pixel (up to the scale/shift the
    calibration may choose freely).
    """
    assert lens.rms_px < 0.3
    assert lens.dist[0] == pytest.approx(DIST[0], abs=0.02) and lens.dist[1] == pytest.approx(
        DIST[1], abs=0.03
    )
    yy, xx = np.mgrid[20:460:10, 20:620:10]
    pts = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float64)
    truth = C.undistort_points(pts, K, DIST)

    def error(model_pts: np.ndarray) -> float:  # in pixels of the 500 px focal length
        a = np.column_stack([model_pts, np.ones(len(model_pts))])
        fit, *_ = np.linalg.lstsq(a, truth, rcond=None)
        return 500 * float(np.abs(a @ fit - truth).max())

    uncorrected = error(C.undistort_points(pts, K, None))
    corrected = error(C.undistort_points(pts, np.array(lens.matrix), np.array(lens.dist)))
    assert uncorrected > 20 and corrected < 1.0, (uncorrected, corrected)


def test_scale_from_the_board_flat_on_the_belt(lens):
    z = 560.0
    view = board_view([0, 0, 0.1], [-110, -60, z])  # parallel to the camera at 560 mm
    corners = C.find_board(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY))
    mm = C.scale_from_board(corners, lens)
    f_new = np.array(lens.new_matrix)[0, 0]
    assert mm == pytest.approx(z / f_new, rel=0.02)


def test_corrected_frames_and_storage(lens, tmp_path):
    corr = C.FrameCorrection(tmp_path)
    assert not corr.active and corr.apply(np.zeros((H, W, 3), np.uint8)).shape == (H, W, 3)
    corr.lens, corr.mm_per_px = lens, 0.5
    corr.save()
    again = C.FrameCorrection(tmp_path)
    assert (
        again.lens is not None
        and again.lens.size == (W, H)
        and again.mm_per_px == 0.5
        and again.stamp
    )
    view = board_view([0.1, 0.1, 0], [-100, -70, 540])
    corners = C.find_board(cv2.cvtColor(again.apply(view), cv2.COLOR_BGR2GRAY))
    assert corners is not None
    small = np.zeros((240, 320, 3), np.uint8)
    assert again.apply(small) is small  # another image size: left alone
    again.clear()
    assert not C.FrameCorrection(tmp_path).active


def test_flat_field_evens_out_dark_corners():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vignette = 1.0 - 0.35 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    rng = np.random.default_rng(0)

    def shot(level: float) -> np.ndarray:
        img = level * vignette[..., None] + rng.normal(0, 2, (H, W, 3))
        return np.clip(img, 0, 255).astype(np.uint8)

    gain = C.flat_from_frames([shot(220) for _ in range(4)])
    corrected = C._apply_gain(shot(150), gain).astype(np.float32)
    corner, centre = corrected[:40, :40].mean(), corrected[220:260, 300:340].mean()
    assert abs(corner - centre) / centre < 0.03
    with pytest.raises(ValueError, match="overexposed"):
        C.flat_from_frames([np.full((H, W, 3), 255, np.uint8)])


class FakeCamera:
    """A USB camera as the calibrator sees it: raw frames, exposure control, correction slot."""

    can_control = True

    def __init__(self, frames):
        self.frames, self.correction, self.exposure, self.sets = (
            list(frames),
            None,
            (8000, 1.0),
            [],
        )

    def raw(self):
        return self.frames[0] if len(self.frames) == 1 else self.frames.pop(0)

    def set_exposure(self, us, gain):
        self.sets.append(us)


def test_calibrator_steps(tmp_path):
    views = [board_view(r, t) for r, t in poses(12, seed=3)]
    msgs: list[tuple[str, str]] = []
    cam = FakeCamera(views)
    cal = C.Calibrator(cam, tmp_path, lambda lvl, txt: msgs.append((lvl, txt)), lambda n: None)
    assert cal.supported and cam.correction is cal.correction
    for _ in range(12):
        cal.capture_view()
    state = cal.compute_lens(SQ)
    assert state["lens"]["views"] == 12 and state["session"]["views"] == 0
    cam.frames = [board_view([0, 0, 0], [-110, -60, 560])]
    assert cal.measure_scale(SQ)["mm_per_px"] > 0
    cam.frames = [np.full((H, W, 3), 200, np.uint8)]
    with pytest.raises(ValueError, match="not found"):
        cal.capture_view()
    assert cal.flat_field()["flat"]
    assert any("Teach the part types in again" in t for _, t in msgs)
    assert C.FrameCorrection(tmp_path).summary()["lens"]["views"] == 12
    cal.remove("all")
    assert not C.FrameCorrection(tmp_path).active


def test_overexposed_sheet_lowers_the_exposure_for_the_flat_field(tmp_path):
    cam = FakeCamera([np.full((H, W, 3), 255, np.uint8)])
    cal = C.Calibrator(cam, tmp_path, lambda *_: None, lambda n: None)
    with pytest.raises(ValueError, match="overexposed"):
        cal.flat_field()
    # halved, then restored
    assert cam.sets[:4] == [4000, 2000, 1000, 500] and cam.sets[-1] == 8000


def test_board_print_has_real_millimetres():
    svg = C.board_svg()
    # page + black squares of 10 × 7
    assert 'width="297.0mm"' in svg and svg.count("<rect ") == 1 + 35


def test_only_the_resting_shots_are_averaged():
    shots = [np.full((4, 4, 3), v, np.uint8) for v in (10, 20, 30, 200)]
    pos = [(0.5, 0.5), (0.5, 0.501), (0.501, 0.5), (0.6, 0.5)]  # the part moves in the 4th shot
    assert resting(pos, 0.004) == 3
    merged = merge_still(shots, pos, 0.004)
    assert len(merged) == 1 and int(merged[0][0, 0, 0]) == 20  # mean of the first three
    assert merge_still(shots, [(0.5, 0.5), (0.6, 0.5), (0.7, 0.5), (0.8, 0.5)], 0.004) is shots


def test_system_without_a_usb_camera_reports_calibration_unsupported(make_system):
    s = make_system()
    assert s.status()["calibration"]["supported"] is False
    with pytest.raises(ValueError, match="only available for USB cameras"):
        s.calibration("view")
    assert s.mode == "idle"
