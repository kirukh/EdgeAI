"""Regression tests for the optimization lab additions."""

import cv2
import numpy as np
import pytest

from qc.alignment import detect_part
from qc.config import LocalizationConfig
from qc.representations import compute
from qc.synthetic import compose, make_part, random_pose


def _sample() -> np.ndarray:
    rng = np.random.default_rng(123)
    return compose(make_part("A", None, rng), random_pose(rng), "front", frame_size=(640, 480), rng=rng)


def test_scharr_representation_is_finite() -> None:
    from qc.alignment import align_part, default_canvas, resize_to_width, to_gray

    frame = _sample()
    work = resize_to_width(frame, 640)
    cfg = LocalizationConfig()
    det = detect_part(to_gray(work), cfg)
    assert det is not None and det.complete
    aligned = align_part(work, det, cfg, default_canvas(det, cfg.canvas_margin_ratio))
    out = compute(aligned, "scharr")
    assert out.dtype == np.float32
    assert out.shape == aligned.norm.shape
    assert np.isfinite(out).all()
    assert float(out.max()) <= 1.0


@pytest.mark.parametrize("blur", [0, 3, 5, 7])
def test_localization_blur_variants_find_part(blur: int) -> None:
    frame = _sample()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cfg = LocalizationConfig(detection_blur=blur)
    det = detect_part(gray, cfg)
    assert det is not None
    assert det.complete


def test_localization_blur_rejects_invalid_kernel() -> None:
    frame = _sample()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    with pytest.raises(ValueError):
        detect_part(gray, LocalizationConfig(detection_blur=4))


def test_camera_fps_range_and_live_simulator():
    from qc.camera import SimulatorSource
    from qc.config import CameraConfig

    cam = SimulatorSource(CameraConfig(fps=20))
    cam.set_fps(30)
    assert cam.cfg.fps == 30
    try:
        cam.set_fps(0)
    except ValueError:
        pass
    else:
        raise AssertionError("FPS below 1 must be rejected")
