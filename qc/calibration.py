"""Camera calibration.

Lens distortion, flat field and scale (mm per pixel) – once per camera set-up.

A cheap webcam lens bends straight lines (barrel distortion): the same part measures differently
depending on where in the image it lies. Simulated with a mild distortion (k1 = −0.08), the
measured hole position scattered by 0.8 px over 27 positions – without distortion by 0.01 px. The
learned tolerances grow by that scatter and small defects slip through. Three corrections, applied
to every camera frame before anything else (``FrameCorrection.apply``):

1. **Flat field** – lens and lamp make the image corners darker (vignetting). A white sheet filling
   the image is photographed once; its smoothed brightness gives a gain per pixel, so an edge is
   measured with the same contrast everywhere.
2. **Lens distortion** – a printed checkerboard (``board_svg``) is photographed in ~15 positions
   and tilts; OpenCV's ``calibrateCamera`` estimates the lens model, every frame is then
   undistorted (``cv2.remap`` with precomputed maps).
3. **Scale** – the checkerboard lies flat on the belt (the plane of the parts): the square size in
   the undistorted image gives millimetres per pixel → dimensions and tolerances in mm.

Everything is stored in ``data/calibration`` (``lens.json``, ``flat.npz``) and belongs to the
camera, not to a part type. Part types taught with another calibration must be taught in again.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PATTERN = (9, 6)  # inner corners of the printed board (10 × 7 squares)
SQUARE_MM = 25.0  # square size of the printed board at 100 % scale
MIN_VIEWS = 10  # lens calibration needs at least this many board views
GRID = 6  # coverage of the image: board corners counted in a 6 × 6 grid
CLIPPED = 250  # grey value from which the white sheet counts as overexposed
MAX_FLAT_GAIN = 3.0


# ------------------------------------------------------------------ printable board
def board_svg(pattern: tuple[int, int] = PATTERN, square_mm: float = SQUARE_MM) -> str:
    """Checkerboard as SVG in real millimetres (A4 landscape). Print at 100 % ("actual size")."""
    cols, rows = pattern[0] + 1, pattern[1] + 1
    page_w, page_h = 297.0, 210.0
    x0, y0 = (page_w - cols * square_mm) / 2, (page_h - rows * square_mm) / 2
    rects = [
        f'<rect x="{x0 + c * square_mm:.2f}" y="{y0 + r * square_mm:.2f}" width="{square_mm}" '
        f'height="{square_mm}"/>'
        for r in range(rows)
        for c in range(cols)
        if (r + c) % 2 == 0
    ]
    note = (
        f"Print at 100 % (actual size). Check one square with a ruler: {square_mm:g} mm. Glue it "
        "onto stiff cardboard – it must be completely flat."
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_w}mm" height="{page_h}mm" '
        f'viewBox="0 0 {page_w} {page_h}"><rect width="100%" height="100%" fill="white"/><g '
        f'fill="black">{"".join(rects)}</g><text x="{page_w / 2}" y="{page_h - 6}" font-size="4" '
        f'text-anchor="middle" font-family="sans-serif">{note}</text></svg>'
    )


def board_points(pattern: tuple[int, int], square_mm: float) -> np.ndarray:
    """3-D coordinates (mm, z = 0) of the inner board corners, in the order OpenCV finds them."""
    grid = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2).astype(np.float32)
    return np.hstack([grid * square_mm, np.zeros((len(grid), 1), np.float32)])


def find_board(gray: np.ndarray, pattern: tuple[int, int] = PATTERN) -> np.ndarray | None:
    """Sub-pixel corners of the checkerboard (N × 1 × 2, float32) or None."""
    if hasattr(cv2, "findChessboardCornersSB"):  # newer, more accurate detector
        found, corners = cv2.findChessboardCornersSB(
            gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if found:
            return np.asarray(corners, np.float32).reshape(-1, 1, 2)
    found, corners = cv2.findChessboardCorners(
        gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    return np.asarray(cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), crit), np.float32)


def undistort_points(
    pts: np.ndarray, k: np.ndarray, d: np.ndarray | None, p: np.ndarray | None = None
) -> np.ndarray:
    """Distorted image points.

    Ideal points (``p`` = camera matrix of the result, None = normalised). Iterates to convergence
    – the default 5 iterations are not enough for strong distortion.
    """
    src = pts.reshape(-1, 1, 2).astype(np.float64)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-10)
    # OpenCV 4; OpenCV 5 takes the criteria directly
    iterate = getattr(cv2, "undistortPointsIter", None)
    if iterate is not None:
        out = iterate(src, k, d, None, p, crit)
    else:
        out = cv2.undistortPoints(src, k, d, None, None, p, crit)
    return np.asarray(out).reshape(-1, 2)


def _gray(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# ------------------------------------------------------------------ the corrections
@dataclass
class LensModel:
    """Camera matrix and distortion of the lens for one image size."""

    size: tuple[int, int]  # image size the calibration was made at (capture size)
    matrix: list[list[float]]
    dist: list[float]
    rms_px: float  # reprojection error of the calibration
    views: int
    new_matrix: list[list[float]] = field(default_factory=list)  # camera matrix after undistortion

    def maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Remap tables for ``cv2.remap`` (computed once)."""
        k, d = np.array(self.matrix), np.array(self.dist)
        nk = np.array(self.new_matrix) if self.new_matrix else k
        return cv2.initUndistortRectifyMap(k, d, None, nk, self.size, cv2.CV_16SC2)

    def undistort_points(self, pts: np.ndarray) -> np.ndarray:
        """Image points → undistorted image points (same pixel grid as the undistorted frame)."""
        k, d = np.array(self.matrix), np.array(self.dist)
        nk = np.array(self.new_matrix) if self.new_matrix else k
        return undistort_points(pts, k, d, nk)


class FrameCorrection:
    """Flat field + lens undistortion for every camera frame, and the scale.

    Stored in ``folder``.
    """

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.lens: LensModel | None = None
        self.flat: np.ndarray | None = None  # gain per pixel (float32, H × W × 1 or × 3)
        self.mm_per_px: float | None = None  # millimetres per pixel of the corrected capture frame
        self.created = ""
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self.load()

    # ---- state
    @property
    def active(self) -> bool:
        """Is any correction (or the scale) set?"""
        return self.lens is not None or self.flat is not None or self.mm_per_px is not None

    @property
    def stamp(self) -> str:
        """Identifies this calibration – stored with every part type taught with it."""
        return self.created

    def summary(self) -> dict[str, Any]:
        """State for the UI."""
        return {
            "lens": None
            if self.lens is None
            else {
                "rms_px": round(self.lens.rms_px, 3),
                "views": self.lens.views,
                "size": list(self.lens.size),
            },
            "flat": self.flat is not None,
            "mm_per_px": self.mm_per_px,
            "created": self.created,
        }

    def describe(self) -> str:
        """One line for the log."""
        if not self.active:
            return "Camera calibration: none (Setup → Camera calibration)"
        parts = []
        if self.lens is not None:
            parts.append(
                f"lens corrected (error {self.lens.rms_px:.2f} px, {self.lens.views} views)"
            )
        if self.flat is not None:
            parts.append("flat field")
        if self.mm_per_px:
            parts.append(f"scale {self.mm_per_px:.4f} mm/px")
        return "Camera calibration: " + ", ".join(parts)

    # ---- applying
    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Raw camera frame → flat-field corrected and undistorted frame (same size)."""
        out = frame
        if self.flat is not None and self.flat.shape[:2] == frame.shape[:2]:
            out = _apply_gain(out, self.flat if out.ndim == 3 else self.flat[..., 0])
        if self.lens is not None and tuple(self.lens.size) == (frame.shape[1], frame.shape[0]):
            if self._maps is None:
                self._maps = self.lens.maps()
            out = cv2.remap(
                out,
                self._maps[0],
                self._maps[1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        return out

    # ---- storage
    def load(self) -> None:
        """Reads ``lens.json`` / ``flat.npz`` (missing files = no correction)."""
        self.lens, self.flat, self.mm_per_px, self.created, self._maps = None, None, None, "", None
        meta = self.folder / "calibration.json"
        if meta.exists():
            data = json.loads(meta.read_text(encoding="utf-8"))
            if data.get("lens"):
                lens = data["lens"]
                self.lens = LensModel(**{**lens, "size": tuple(lens["size"])})
            self.mm_per_px = data.get("mm_per_px")
            self.created = data.get("created", "")
        flat = self.folder / "flat.npz"
        if flat.exists():
            with np.load(flat) as npz:
                self.flat = npz["gain"].astype(np.float32)

    def save(self) -> None:
        """Writes the calibration; every change gets a new stamp."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.created = datetime.now().isoformat(timespec="seconds")
        data = {
            "created": self.created,
            "lens": asdict(self.lens) if self.lens else None,
            "mm_per_px": self.mm_per_px,
        }
        (self.folder / "calibration.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        flat = self.folder / "flat.npz"
        if self.flat is not None:
            np.savez_compressed(flat, gain=self.flat)
        elif flat.exists():
            flat.unlink()
        self._maps = None

    def clear(self) -> None:
        """Removes the whole calibration."""
        for name in ("calibration.json", "flat.npz"):
            (self.folder / name).unlink(missing_ok=True)
        self.load()


def _apply_gain(frame: np.ndarray, gain: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out


# ------------------------------------------------------------------ computing a calibration
def lens_from_views(
    views: list[np.ndarray],
    size: tuple[int, int],
    pattern: tuple[int, int] = PATTERN,
    square_mm: float = SQUARE_MM,
) -> LensModel:
    """Lens model from the board corners of several views (``find_board`` results)."""
    if len(views) < MIN_VIEWS:
        raise ValueError(f"At least {MIN_VIEWS} board pictures are needed (now {len(views)}).")
    obj = [board_points(pattern, square_mm)] * len(views)
    # k3 fixed: with k1, k2 a webcam lens is described well, and the model does not run wild in
    # image
    # corners the board never reached
    rms, k, d, _, _ = cv2.calibrateCamera(obj, views, size, None, None, flags=cv2.CALIB_FIX_K3)
    nk, _ = cv2.getOptimalNewCameraMatrix(k, d, size, 0, size)  # alpha 0: no black border
    return LensModel(
        size=(int(size[0]), int(size[1])),
        matrix=np.asarray(k).tolist(),
        dist=np.asarray(d).ravel().tolist(),
        rms_px=float(rms),
        views=len(views),
        new_matrix=np.asarray(nk).tolist(),
    )


def coverage(views: list[np.ndarray], size: tuple[int, int]) -> float:
    """Share of the image (6 × 6 grid) in which board corners were seen.

    The lens model is only reliable where the board has been.
    """
    seen = np.zeros((GRID, GRID), bool)
    for v in views:
        p = v.reshape(-1, 2)
        gx = np.clip((p[:, 0] / size[0] * GRID).astype(int), 0, GRID - 1)
        gy = np.clip((p[:, 1] / size[1] * GRID).astype(int), 0, GRID - 1)
        seen[gy, gx] = True
    return float(seen.mean())


def scale_from_board(
    corners: np.ndarray,
    lens: LensModel | None,
    pattern: tuple[int, int] = PATTERN,
    square_mm: float = SQUARE_MM,
) -> float:
    """Millimetres per pixel from a board lying flat on the belt (corners in the RAW frame)."""
    pts = (
        lens.undistort_points(corners)
        if lens is not None
        else corners.reshape(-1, 2).astype(np.float64)
    )
    grid = pts.reshape(pattern[1], pattern[0], 2)
    steps = np.concatenate(
        [
            np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(),  # along the rows
            np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel(),  # along the columns
        ]
    )
    return float(square_mm / np.median(steps))


def flat_from_frames(frames: list[np.ndarray]) -> np.ndarray:
    """Gain per pixel from pictures of a white sheet filling the image (brightest place = 1.0)."""
    mean = np.mean(np.stack(frames).astype(np.float32), axis=0)
    if float(np.mean(mean >= CLIPPED)) > 0.01:
        raise ValueError(
            "The white sheet is overexposed – lower the exposure or the light and try again."
        )
    h, w = mean.shape[:2]
    small = cv2.resize(mean, (64, max(8, round(64 * h / w))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.0)  # removes paper texture, keeps the vignetting
    smooth = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    lum = smooth.mean(axis=2, keepdims=True) if smooth.ndim == 3 else smooth[..., None]
    if float(np.min(lum)) < 20:
        raise ValueError("The white sheet is too dark or does not fill the image.")
    gain: np.ndarray = np.clip(float(np.percentile(lum, 99)) / lum, 1.0, MAX_FLAT_GAIN).astype(
        np.float32
    )
    return gain


class CalibrationSession:
    """The board pictures collected in the setup area until the lens model is computed."""

    def __init__(self, pattern: tuple[int, int] = PATTERN):
        self.pattern = pattern
        self.views: list[np.ndarray] = []
        self.size: tuple[int, int] | None = None

    def add(self, frame: np.ndarray) -> bool:
        """Looks for the board in a raw frame; True if found (the view is kept)."""
        size = (frame.shape[1], frame.shape[0])
        if self.size is not None and size != self.size:
            self.views = []
        self.size = size
        corners = find_board(_gray(frame), self.pattern)
        if corners is None:
            return False
        self.views.append(corners)
        return True

    def state(self) -> dict[str, Any]:
        """Number of views and image coverage for the UI."""
        return {
            "views": len(self.views),
            "needed": MIN_VIEWS,
            "coverage": round(coverage(self.views, self.size), 2)
            if self.size and self.views
            else 0.0,
        }


class Calibrator:
    """The calibration steps of the setup area.

    Board pictures → lens model, board flat on the belt → scale, white sheet → flat field. Applies
    the result to the camera (USB camera: before the zoom).
    """

    def __init__(
        self,
        camera: Any,
        folder: str | Path,
        log: Any,
        wait_frames: Any,
        on_change: Any = None,
    ):
        self.camera, self.log, self.wait_frames = camera, log, wait_frames
        self.on_change = on_change  # called after every change (the system updates the scale)
        self.correction = FrameCorrection(folder)
        self.session = CalibrationSession()
        self.last_view: bool | None = None  # was the board found in the last picture?
        self.supported = hasattr(camera, "correction") and hasattr(camera, "raw")
        if self.supported:
            camera.correction = self.correction

    # ---- pictures
    def _raw(self) -> np.ndarray:
        self.wait_frames(2)
        frame = self.camera.raw() if self.supported else None
        if frame is None:
            raise ValueError("No camera image.")
        return np.asarray(frame)

    def _require(self) -> None:
        if not self.supported:
            raise ValueError("Camera calibration is only available for USB cameras.")

    def capture_view(self) -> dict[str, Any]:
        """One picture of the board (held in a new position/tilt) for the lens calibration."""
        self._require()
        self.last_view = self.session.add(self._raw())
        if not self.last_view:
            raise ValueError(
                "Checkerboard not found – the whole board must be visible, sharp and evenly lit "
                "(no reflections)."
            )
        return self.state()

    def compute_lens(self, square_mm: float) -> dict[str, Any]:
        """Lens model from the collected pictures; frames are undistorted from now on."""
        self._require()
        s = self.session
        if s.size is None:
            raise ValueError("No board pictures yet.")
        lens = lens_from_views(s.views, s.size, s.pattern, float(square_mm))
        if coverage(s.views, s.size) < 0.6:
            self.log(
                "warn",
                "The board pictures cover only part of the image – the edges may be less exact.",
            )
        self.correction.lens = lens
        if self.correction.mm_per_px:  # the scale was measured on the uncorrected image
            self.correction.mm_per_px = None
            self.log(
                "warn",
                "Measure the scale again (board flat on the belt) – the lens correction changes "
                "it.",
            )
        self._saved(
            f"Lens calibrated from {lens.views} pictures, remaining error {lens.rms_px:.2f} px."
        )
        self.session = CalibrationSession()
        return self.state()

    def measure_scale(self, square_mm: float) -> dict[str, Any]:
        """Board flat on the belt (where the parts lie) → millimetres per pixel."""
        self._require()
        frame = self._raw()
        corners = find_board(_gray(frame), self.session.pattern)
        if corners is None:
            raise ValueError(
                "Checkerboard not found – lay it flat on the belt, completely in the picture."
            )
        self.correction.mm_per_px = scale_from_board(
            corners, self.correction.lens, self.session.pattern, square_mm
        )
        self._saved(f"Scale measured: {self.correction.mm_per_px:.4f} mm per camera pixel.")
        return self.state()

    def flat_field(self) -> dict[str, Any]:
        """White sheet filling the picture → brightness correction (vignetting)."""
        self._require()
        cam = self.camera
        # (µs, gain) set by the camera setup, restored afterwards
        before = getattr(cam, "exposure", None)
        exposure = before or (4000, 1.0)
        try:
            # a white sheet is much brighter than a part: shorten the exposure
            for attempt in range(5):
                frames = [self._raw() for _ in range(8)]
                try:
                    self.correction.flat = flat_from_frames(frames)
                    break
                except ValueError as e:
                    if (
                        "overexposed" not in str(e)
                        or attempt == 4
                        or not getattr(cam, "can_control", False)
                    ):
                        raise
                    exposure = (max(1, exposure[0] // 2), exposure[1])
                    cam.set_exposure(*exposure)
                    self.wait_frames(6)
        finally:
            if before is not None and exposure != before:
                cam.set_exposure(*before)
        gain = float(np.max(self.correction.flat)) if self.correction.flat is not None else 1.0
        self._saved(f"Flat field recorded (corners brightened up to ×{gain:.2f}).")
        return self.state()

    def remove(self, what: str = "all") -> dict[str, Any]:
        """Removes the lens model, the flat field, the scale or everything."""
        c = self.correction
        if what in ("lens", "all"):
            c.lens = None
        if what in ("flat", "all"):
            c.flat = None
        if what in ("scale", "all"):
            c.mm_per_px = None
        if what == "all":
            self.session = CalibrationSession()
        self._saved(
            "Camera calibration removed." if what == "all" else f"Calibration ({what}) removed."
        )
        return self.state()

    def _saved(self, text: str) -> None:
        self.correction.save()
        self.log(
            "ok", text + " Teach the part types in again – they were taught with the old images."
        )
        if self.on_change is not None:
            self.on_change()

    def state(self) -> dict[str, Any]:
        """Everything the setup page shows."""
        return {
            "supported": self.supported,
            **self.correction.summary(),
            "session": self.session.state(),
            "last_view": self.last_view,
            "pattern": list(self.session.pattern),
            "square_mm": SQUARE_MM,
        }
