"""Find the part and bring it into a normalised pose.

Steps per image:
1. Grayscale + Otsu threshold → separate the part from the conveyor
   (automatic polarity: front light = bright part on a dark belt,
   backlight = dark part in front of a bright background).
2. Largest outer contour that lies completely inside the image = part – rails, belt edges
   and other structures that run out of the image are ignored; ``minAreaRect`` gives
   position and angle.
3. Coarse affine transform: long side of the bounding rectangle horizontal,
   part centroid in the centre of a fixed canvas.
4. Rotation search: the part is compared with the reference at all angles
   (0–360°, optionally also mirrored). This makes the alignment independent
   of the part shape – rectangles, squares, triangles, discs, … – and of the
   rotation in which the part arrives on the conveyor.
5. Optional ECC fine alignment to the mean reference image (sub-pixel).
6. Photometric normalisation: background → 0, part → 1.
   This cancels out small brightness fluctuations of the lighting.

All transforms are stored as a 3×3 matrix ``to_orig`` so that defect locations
can later be projected back exactly into the original image.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import cv2
import numpy as np

from .config import LocalizationConfig


@dataclass
class PartDetection:
    """Result of ``detect_part``: outline, masks and position of the part in the image."""

    contour: np.ndarray
    rect: tuple[Any, ...]  # cv2.minAreaRect
    filled_mask: np.ndarray  # outer contour filled (including holes)
    part_mask: np.ndarray  # actual material (without holes)
    polarity: str  # "bright" | "dark" (part relative to background)
    complete: bool  # part lies completely inside the image
    area_ratio: float
    centroid: tuple[float, float]


@dataclass
class AlignedPart:
    """The part brought into the normalised pose of its model (canvas coordinates).

    Ready for the inspection methods.
    """

    frame: np.ndarray  # working image (BGR), basis for the visualisation
    bgr: np.ndarray  # aligned part (BGR)
    gray: np.ndarray  # aligned, uint8
    norm: np.ndarray  # aligned, float32, background≈0, part≈1
    filled_mask: np.ndarray  # aligned, uint8 0/255
    part_mask: np.ndarray  # aligned, uint8 0/255
    to_orig: np.ndarray  # 3×3: canvas coordinates → working image coordinates
    rect: tuple[Any, ...]
    polarity: str
    part_level: float
    bg_level: float


def to_gray(img: np.ndarray) -> np.ndarray:
    """Grayscale copy of a BGR image (a gray image is returned unchanged)."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    """Image scaled to ``width`` pixels, keeping the aspect ratio."""
    h, w = img.shape[:2]
    if w == width:
        return img
    scale = width / w
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (width, int(round(h * scale))), interpolation=interp)


def _foreground(blur: np.ndarray, t: float, polarity: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Binary image of the part's polarity and its outer contours."""
    binary: np.ndarray = ((blur > t) if polarity == "bright" else (blur <= t)).astype(
        np.uint8
    ) * 255
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return binary, list(contours)


def _inside(contour: np.ndarray, shape: tuple[int, ...], m: int) -> bool:
    x, y, bw, bh = cv2.boundingRect(contour)
    return bool(x > m and y > m and x + bw < shape[1] - m and y + bh < shape[0] - m)


def _contrast(blur: np.ndarray, contour: np.ndarray) -> float:
    """Brightness difference between an object and a ring around it."""
    x, y, w, h = cv2.boundingRect(contour)
    p = 8  # ring width
    x0, y0 = max(0, x - p), max(0, y - p)
    roi = blur[y0 : y + h + p, x0 : x + w + p]
    inner = np.zeros(roi.shape, np.uint8)
    cv2.drawContours(inner, [contour - (x0, y0)], -1, 255, cv2.FILLED)
    ring = cv2.subtract(cv2.dilate(inner, np.ones((2 * p + 1, 2 * p + 1), np.uint8)), inner)
    if not ring.any():
        return 0.0
    return abs(float(roi[inner > 0].mean()) - float(roi[ring > 0].mean()))


def _parts_inside(
    blur: np.ndarray, contours: list[np.ndarray], m: int, min_area: float, min_contrast: float
) -> list[np.ndarray]:
    """Objects that can be a part: completely inside the image, large enough, clearly set off."""
    return [
        c
        for c in contours
        if cv2.contourArea(c) >= min_area
        and _inside(c, blur.shape, m)
        and _contrast(blur, c) >= min_contrast
    ]


def detect_part(gray: np.ndarray, cfg: LocalizationConfig) -> PartDetection | None:
    """Finds the part.

    The largest object that lies completely inside the image, otherwise the largest object (part
    entering or leaving the image → ``complete`` is False). Or ``None``.
    """
    k = cfg.detection_blur  # validated by the configuration: 0 (off) or an odd kernel size
    blur = cv2.GaussianBlur(gray, (k, k), 0) if k else gray
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m, min_area = cfg.border_margin_px, cfg.min_part_area_ratio * gray.shape[0] * gray.shape[1]

    if cfg.polarity == "auto":
        # The polarity in which a large object lies completely inside the image is the part's.
        # Bright rails or a dark belt that run out of the image do not count (they made the
        # border rule below take the belt for the part). Otherwise – part entering or leaving –
        # the background is what touches the image border.
        candidates = {p: _foreground(blur, t, p) for p in ("bright", "dark")}
        found = {
            p: _parts_inside(blur, c[1], m, min_area, cfg.min_part_contrast)
            for p, c in candidates.items()
        }
        size = {p: max((cv2.contourArea(c) for c in found[p]), default=0.0) for p in found}
        polarity = max(size, key=lambda p: size[p])
        if not found[polarity]:
            h, w = gray.shape
            b = max(2, int(0.04 * min(h, w)))
            border = np.concatenate(
                [blur[:b].ravel(), blur[-b:].ravel(), blur[:, :b].ravel(), blur[:, -b:].ravel()]
            )
            polarity = "dark" if np.median(border) > t else "bright"
        binary, contours = candidates[polarity]
        parts = found[polarity]
    else:
        polarity = cfg.polarity
        binary, contours = _foreground(blur, t, polarity)
        parts = _parts_inside(blur, contours, m, min_area, cfg.min_part_contrast)
    if not contours:
        return None
    contour = max(parts or contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    area_ratio = area / float(gray.shape[0] * gray.shape[1])
    if area_ratio < cfg.min_part_area_ratio:
        return None

    x, y, bw, bh = cv2.boundingRect(contour)
    complete = _inside(contour, gray.shape, m)

    filled = np.zeros_like(gray)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    part_mask = cv2.bitwise_and(binary, filled)

    mom = cv2.moments(contour)
    centroid = (
        (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"])
        if mom["m00"]
        else (x + bw / 2, y + bh / 2)
    )

    return PartDetection(
        contour=contour,
        rect=cv2.minAreaRect(contour),
        filled_mask=filled,
        part_mask=part_mask,
        polarity=polarity,
        complete=complete,
        area_ratio=area_ratio,
        centroid=centroid,
    )


def _coarse_angle(rect: tuple[Any, ...]) -> float:
    box = cv2.boxPoints(rect)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    angle = math.degrees(math.atan2(long_edge[1], long_edge[0]))
    # normalise to (-90, 90] → minimal rotation; the reference settles the 180° question later
    while angle > 90:
        angle -= 180
    while angle <= -90:
        angle += 180
    return angle


def default_canvas(det: PartDetection, margin_ratio: float) -> tuple[int, int]:
    """Canvas size so that the part fits around its centroid (in coarse orientation)."""
    cx, cy = det.centroid
    a = math.radians(_coarse_angle(det.rect))
    pts = det.contour.reshape(-1, 2).astype(np.float64) - (cx, cy)
    # same rotation as cv2.getRotationMatrix2D(angle): x' = cos·x + sin·y, y' = −sin·x + cos·y
    rx = np.cos(a) * pts[:, 0] + np.sin(a) * pts[:, 1]
    ry = -np.sin(a) * pts[:, 0] + np.cos(a) * pts[:, 1]
    ex, ey = np.abs(rx).max(), np.abs(ry).max()
    pad = margin_ratio * 2 * max(ex, ey)
    cw = int(math.ceil((2 * ex + 2 * pad) / 2) * 2)
    ch = int(math.ceil((2 * ey + 2 * pad) / 2) * 2)
    return cw, ch


def _coarse_matrix(det: PartDetection, canvas: tuple[int, int]) -> np.ndarray:
    """3×3 matrix working image → canvas (long side horizontal, centroid in the centre)."""
    cx, cy = det.centroid
    m = cv2.getRotationMatrix2D((cx, cy), _coarse_angle(det.rect), 1.0)
    m[0, 2] += canvas[0] / 2.0 - cx
    m[1, 2] += canvas[1] / 2.0 - cy
    return np.vstack([m, [0, 0, 1]])


def _canvas_rotation(canvas: tuple[int, int], angle: float, mirror: bool = False) -> np.ndarray:
    """3×3 matrix: rotate (and optionally mirror) the canvas about its centre."""
    w, h = canvas
    r = np.vstack([cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0), [0, 0, 1]])
    if mirror:
        r = r @ np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    return r


def _warp(
    img: np.ndarray,
    to_canvas: np.ndarray,
    canvas: tuple[int, int],
    nearest: bool = False,
    border_value: float | tuple[int, ...] = 0,
) -> np.ndarray:
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(
        img,
        to_canvas[:2],
        canvas,
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _normalize(gray: np.ndarray, bg: float, part: float) -> np.ndarray:
    denom = part - bg
    if abs(denom) < 1e-3:
        denom = 1e-3 if denom >= 0 else -1e-3
    out: np.ndarray = np.clip((gray.astype(np.float32) - bg) / denom, -0.5, 1.5).astype(np.float32)
    return out


def _masked_median(gray: np.ndarray, mask: np.ndarray) -> float | None:
    """Median of a uint8 image inside a mask via a 256-bin histogram.

    Same result as np.median (to ½ grey level) but several times faster on a Raspberry Pi.
    """
    if gray.dtype != np.uint8:
        vals = gray[mask > 0]
        return float(np.median(vals)) if vals.size else None
    hist = cv2.calcHist([gray], [0], mask, [256], [0, 256]).ravel()
    n = hist.sum()
    if n == 0:
        return None
    cum = np.cumsum(hist)
    lo = int(np.searchsorted(cum, (n - 1) / 2.0, side="right"))  # lower middle element
    hi = int(np.searchsorted(cum, n / 2.0, side="right")) if n % 2 == 0 else lo
    return (lo + hi) / 2.0


def levels(gray: np.ndarray, det: PartDetection) -> tuple[float, float]:
    """(part, background) brightness.

    Medians inside the part and outside it, for the photometric normalisation.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner = cv2.erode(det.part_mask, k)
    outer = cv2.dilate(det.filled_mask, k, iterations=2)
    part_level = _masked_median(gray, inner)
    if part_level is None:
        part_level = _masked_median(gray, det.part_mask) or 0.0
    bg_level = _masked_median(gray, cv2.bitwise_not(outer))
    if bg_level is None:
        bg_level = float(255 - part_level)
    return part_level, bg_level


def _masked_blur(img: np.ndarray, mask: np.ndarray, sigma: float, fallback: float) -> np.ndarray:
    """Smoothed brightness of ``img`` inside ``mask``.

    Filled in where the mask is empty (normalised convolution, computed on a 4× smaller image –
    illumination changes slowly).
    """
    h, w = img.shape
    f = 4
    small = (max(1, w // f), max(1, h // f))
    m = cv2.resize((mask > 0).astype(np.float32), small, interpolation=cv2.INTER_AREA)
    v = cv2.resize(img.astype(np.float32) * (mask > 0), small, interpolation=cv2.INTER_AREA)
    s = max(1.0, sigma / f)
    num, den = cv2.GaussianBlur(v, (0, 0), s), cv2.GaussianBlur(m, (0, 0), s)
    out = np.where(den > 0.02, num / np.maximum(den, 1e-6), fallback).astype(np.float32)
    big: np.ndarray = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    return big


def normalized_image(
    gray: np.ndarray, det: PartDetection, part_level: float, bg_level: float, local: bool
) -> np.ndarray:
    """Working image normalised to background 0, part 1 (float32).

    ``local``: part and background brightness are estimated per place (smoothed over a sixth of the
    part size). With a brightness gradient over the part a single global level puts the 50 % edge
    at different places on the dark and on the bright side – simulated with 30 % more light on one
    side, the hole position scattered by 0.16 px over 24 placements, without the gradient by
    0.01 px. Defects are far smaller than the smoothing and stay visible.
    """
    if not local:
        return _normalize(gray, bg_level, part_level)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner = cv2.erode(det.part_mask, k)
    if not inner.any():
        inner = det.part_mask
    outside = cv2.bitwise_not(cv2.dilate(det.filled_mask, k, iterations=2))
    _, _, w, h = cv2.boundingRect(det.contour)
    sigma = max(8.0, max(w, h) / 6.0)
    # robust: scratches, stains or reflections must not pull the local level (clipped to ±25 % of
    # the contrast)
    span = 0.25 * abs(part_level - bg_level)
    part = _masked_blur(
        np.clip(gray, part_level - span, part_level + span), inner, sigma, part_level
    )
    bg = _masked_blur(np.clip(gray, bg_level - span, bg_level + span), outside, sigma, bg_level)
    denom = part - bg
    sign = np.where(denom >= 0, 1.0, -1.0).astype(np.float32)
    denom = sign * np.maximum(np.abs(denom), 1e-3)
    out: np.ndarray = np.clip((gray.astype(np.float32) - bg) / denom, -0.5, 1.5).astype(np.float32)
    return out


def _render_norm(
    gray: np.ndarray,
    to_canvas: np.ndarray,
    canvas: tuple[int, int],
    part_level: float,
    bg_level: float,
    norm_work: np.ndarray | None = None,
) -> np.ndarray:
    """Normalised part on the canvas.

    The warped ``norm_work`` (local levels), or – global levels – the warped grey image normalised
    with ``part_level`` / ``bg_level``.
    """
    if norm_work is not None:
        return _warp(norm_work, to_canvas, canvas, border_value=0.0)
    return _normalize(
        _warp(gray, to_canvas, canvas, border_value=int(bg_level)), bg_level, part_level
    )


def render(
    frame: np.ndarray,
    gray: np.ndarray,
    det: PartDetection,
    to_canvas: np.ndarray,
    canvas: tuple[int, int],
    part_level: float,
    bg_level: float,
    norm_work: np.ndarray | None = None,
) -> AlignedPart:
    """Warps the part onto the canvas and normalises it (background 0, part 1) → ``AlignedPart``.

    ``norm_work``: the normalised working image (``normalized_image``); None = global levels.
    """
    gray_c = _warp(gray, to_canvas, canvas, border_value=int(bg_level))
    bgr_c = _warp(frame, to_canvas, canvas, border_value=(int(bg_level),) * 3)
    filled_c = _warp(det.filled_mask, to_canvas, canvas, nearest=True)
    part_c = _warp(det.part_mask, to_canvas, canvas, nearest=True)
    return AlignedPart(
        frame=frame,
        bgr=bgr_c,
        gray=gray_c,
        norm=_normalize(gray_c, bg_level, part_level)
        if norm_work is None
        else _render_norm(gray, to_canvas, canvas, part_level, bg_level, norm_work),
        filled_mask=filled_c,
        part_mask=part_c,
        to_orig=np.linalg.inv(to_canvas),
        rect=det.rect,
        polarity=det.polarity,
        part_level=part_level,
        bg_level=bg_level,
    )


def _search_patch(norm: np.ndarray, size: int = 96) -> np.ndarray:
    """Downscaled image on a square canvas.

    The canvas centre (= part centroid) maps exactly onto the patch centre, so rotations about the
    patch centre are exact.
    """
    h, w = norm.shape
    s = size / max(h, w)
    side = int(math.ceil(math.hypot(w, h) * s)) + 2
    # anti-aliasing
    src = cv2.GaussianBlur(np.clip(norm, 0, 1).astype(np.float32), (0, 0), max(0.5, 0.5 / s))
    m = np.array(
        [[s, 0, side / 2.0 - s * w / 2.0], [0, s, side / 2.0 - s * h / 2.0]], dtype=np.float64
    )
    return cv2.warpAffine(src, m, (side, side), flags=cv2.INTER_LINEAR)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two images of the same size.

    1 = identical up to brightness and contrast.
    """
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _inner_region(reference_norm: np.ndarray) -> np.ndarray:
    """Interior of the reference part (outline filled, slightly eroded).

    Where the hole pattern is.
    """
    binary = (reference_norm > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def _rotate_canvas_image(img: np.ndarray, angle: float, mirror: bool) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(
        img, _canvas_rotation((w, h), angle, mirror)[:2], (w, h), flags=cv2.INTER_LINEAR
    )


_REF_CACHE: dict[tuple[int, str], tuple[np.ndarray, object]] = {}
_T = TypeVar("_T")


def _ref_cached(reference: np.ndarray, key: str, build: Callable[[], _T]) -> _T:
    """Per-reference precomputation (the reference image is fixed per model).

    Computed once, reused for every inspected part. Keyed by object identity; the array itself is
    kept in the entry so its id cannot be reused while cached.
    """
    k = (id(reference), key)
    hit = _REF_CACHE.get(k)
    if hit is not None and hit[0] is reference:
        return cast(_T, hit[1])
    if len(_REF_CACHE) > 32:
        _REF_CACHE.clear()
    val = build()
    _REF_CACHE[k] = (reference, val)
    return val


def _rotation_bank(
    reference_norm: np.ndarray, patch: int = 72
) -> tuple[tuple[int, ...], np.ndarray]:
    """The small reference patch rotated by −0…−359° (1° steps).

    Each row zero-mean and unit-length.

    ncc(rotate(img, a), ref) == ncc(img, rotate(ref, −a)) – the content fits into the square patch
    in every rotation – so the whole 360° search becomes ONE matrix–vector product instead of
    360 image rotations (a few ms instead of ~250 ms on a Raspberry Pi 3).
    """
    ref = _search_patch(reference_norm, patch)
    side = ref.shape[0]
    c = (side / 2.0, side / 2.0)
    rows = []
    for a in range(360):
        r = cv2.warpAffine(
            ref, cv2.getRotationMatrix2D(c, -float(a), 1.0), (side, side), flags=cv2.INTER_LINEAR
        ).ravel()
        r = r - r.mean()
        rows.append(r / (np.linalg.norm(r) + 1e-9))
    return ref.shape, np.asarray(rows, dtype=np.float32)


def find_rotation(
    norm: np.ndarray,
    reference_norm: np.ndarray,
    allow_mirror: bool = False,
    step: float = 4.0,
    mode: str = "full",
) -> tuple[float, bool, float]:
    """Angle (and mirroring) at which the part best matches the reference.

    1. Search over 0–360° in 1° steps on a small image, as one matrix product against
       precomputed rotated references.
    2. All local maxima (within ±``step``°) that score almost as well as the best one are
       candidates – e.g. 0°/90°/180°/270° for a square, 0°/120°/240° for a triangle.
    3. The candidates are compared in full resolution *inside* the part only,
       i.e. by their hole pattern, because the outline alone cannot tell them apart.
    Returns (angle, mirrored, similarity).
    """
    shape, bank = _ref_cached(reference_norm, "bank", lambda: _rotation_bank(reference_norm))
    img = _search_patch(norm, 72)
    if img.shape != shape:
        img = cv2.resize(img, shape[::-1], interpolation=cv2.INTER_AREA)

    def unit(v: np.ndarray) -> np.ndarray:
        v = v.ravel().astype(np.float32)
        v = v - v.mean()
        return v / (float(np.linalg.norm(v)) + 1e-9)

    w = max(1, int(round(step)))
    candidates = []
    for mirror in (False, True) if allow_mirror else (False,):
        scores = bank @ unit(cv2.flip(img, 1) if mirror else img)  # score per angle 0…359
        idx: np.ndarray | list[int]
        if mode == "full":
            ext = np.concatenate([scores[-w:], scores, scores[:w]])
            win = np.lib.stride_tricks.sliding_window_view(ext, 2 * w + 1).max(axis=1)
            idx = np.flatnonzero(scores >= win)  # local maxima (circular)
        else:  # "flip": only around 0° and 180°
            idx = [
                int(max(range(-w, w + 1), key=lambda d: scores[(base + d) % 360]) + base) % 360
                for base in (0, 180)
            ]
        candidates += [(float(scores[i]), float(i), mirror) for i in idx]
    best_coarse = max(sc for sc, _, _ in candidates)
    candidates = sorted([cd for cd in candidates if cd[0] >= best_coarse - 0.15], reverse=True)[:8]

    region = _ref_cached(reference_norm, "region", lambda: _inner_region(reference_norm))
    ref_full = _ref_cached(reference_norm, "clip", lambda: np.clip(reference_norm, 0, 1))
    ref_vals = _ref_cached(
        reference_norm, "clip_region", lambda: ref_full[region] if region.any() else ref_full
    )
    norm_c = np.clip(norm, 0, 1)
    best: tuple[float, bool, float] | None = None
    for _, a, mirror in candidates:
        cand = _rotate_canvas_image(norm_c, a, mirror)
        sc = ncc(cand[region], ref_vals) if region.any() else ncc(cand, ref_vals)
        if best is None or sc > best[2]:
            best = (a % 360, mirror, sc)
    assert best is not None  # the global maximum is always a candidate
    return best


def align_part(
    frame: np.ndarray,
    det: PartDetection,
    cfg: LocalizationConfig,
    canvas: tuple[int, int] | None = None,
    reference_norm: np.ndarray | None = None,
) -> AlignedPart:
    """Aligns the detected part (see module docstring)."""
    gray = to_gray(frame)
    if canvas is None:
        canvas = default_canvas(det, cfg.canvas_margin_ratio)
    part_level, bg_level = levels(gray, det)
    nw = (
        normalized_image(gray, det, part_level, bg_level, True) if cfg.shading_correction else None
    )

    to_canvas = _coarse_matrix(det, canvas)
    if reference_norm is None:
        return render(frame, gray, det, to_canvas, canvas, part_level, bg_level, nw)

    # Intermediate steps only need the normalised grey image; colour image and masks are
    # rendered once, at the end (saves 2 × 3 full-canvas warps per part on a small Pi).
    norm = _render_norm(gray, to_canvas, canvas, part_level, bg_level, nw)

    # In which rotation (0–360°, optionally mirrored) does the part match the reference?
    angle, mirror = 0.0, False
    if cfg.rotation_search in ("full", "flip") or cfg.allow_mirror:
        mode = cfg.rotation_search if cfg.rotation_search in ("full", "flip") else "flip"
        angle, mirror, _ = find_rotation(norm, reference_norm, cfg.allow_mirror, mode=mode)
        if cfg.rotation_search == "off" and not mirror:
            angle = 0.0
    if angle % 360 != 0 or mirror:
        to_canvas = _canvas_rotation(canvas, angle, mirror) @ to_canvas
        norm = _render_norm(gray, to_canvas, canvas, part_level, bg_level, nw)

    if cfg.use_ecc_refine:
        datum = _ref_cached(
            reference_norm,
            f"datum_{cfg.ecc_datum}",
            lambda: _use_outline_datum(cfg, reference_norm),
        )
        refined = _ecc_refine(
            frame,
            gray,
            det,
            norm,
            to_canvas,
            canvas,
            reference_norm,
            part_level,
            bg_level,
            datum,
            nw,
        )
        if refined is not None:
            return refined
    return render(frame, gray, det, to_canvas, canvas, part_level, bg_level, nw)


def _use_outline_datum(cfg: LocalizationConfig, reference_norm: np.ndarray) -> bool:
    """Align on the outer contour only (datum edges).

    Except for round outlines, which carry no rotation information; then the holes must be used as
    well.
    """
    if cfg.ecc_datum == "outline":
        return True
    if cfg.ecc_datum == "all":
        return False
    binary = (reference_norm > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return False
    c = max(contours, key=cv2.contourArea)
    circularity = 4 * math.pi * cv2.contourArea(c) / max(1.0, cv2.arcLength(c, True) ** 2)
    return bool(circularity < 0.9)


def _ecc_refine(
    frame: np.ndarray,
    gray: np.ndarray,
    det: PartDetection,
    norm: np.ndarray,
    to_canvas: np.ndarray,
    canvas: tuple[int, int],
    ref: np.ndarray,
    part_level: float,
    bg_level: float,
    outline_datum: bool = False,
    norm_work: np.ndarray | None = None,
) -> AlignedPart | None:
    """ECC fine alignment of a roughly aligned part to the reference (sub-pixel).

    Returns None if ECC fails or the correction is implausible (> 10 % of the canvas or > 5°).
    """

    # Registration on the smoothed shape only. Surface texture such as brushed metal
    # rotates with the part and would otherwise bias the result.
    # outline_datum=True: only the filled outer contour is used (like datum edges on a
    # drawing), so a displaced hole cannot pull the alignment and hide its own offset.
    # The grey values at the edge are kept (sub-pixel information); only the interior,
    # at least 2 px away from any edge, is flattened to 1 to remove texture.
    def shape(img: np.ndarray) -> np.ndarray:
        img = np.clip(img, 0, 1).astype(np.float32)
        binary = (img > 0.5).astype(np.uint8)
        if outline_datum:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                binary = np.zeros_like(binary)
                cv2.drawContours(binary, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
        interior = cv2.erode(binary, np.ones((5, 5), np.uint8)) > 0
        out = np.where(
            interior,
            1.0,
            img if not outline_datum else np.where(binary > 0, np.maximum(img, 0.5 * binary), img),
        )
        return cv2.GaussianBlur(out.astype(np.float32), (0, 0), 1.0)

    # ECC on the half-resolution image (4× fewer pixels). The smoothed edge image keeps
    # sub-pixel information – a second pass at full resolution was measured to bring no
    # accuracy gain (0.155 vs 0.156 px) but doubled the time.
    def half(x: np.ndarray) -> np.ndarray:
        return cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)

    # fixed per model
    tmpl_half = _ref_cached(ref, f"ecc_tmpl_{outline_datum}", lambda: half(shape(ref)))
    img = shape(norm)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        # Any: the OpenCV 5 type stubs allow no mask (None) only without gaussFiltSize
        ecc: Any = cv2.findTransformECC
        _, warp = ecc(
            tmpl_half,
            half(img),
            warp,
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
            None,
            3,
        )
        warp[:, 2] *= 2.0
    except cv2.error:
        return None
    # Plausibility check: only accept small corrections
    shift = float(np.hypot(warp[0, 2], warp[1, 2]))
    angle = abs(math.degrees(math.atan2(warp[1, 0], warp[0, 0])))
    if shift > 0.1 * canvas[0] or angle > 5:
        return None
    w3 = np.vstack([warp.astype(np.float64), [0, 0, 1]])
    # ECC: aligned(W·x) ≈ ref(x)  →  canvas→original = inv(to_canvas) · W
    to_orig = np.linalg.inv(to_canvas) @ w3
    return render(
        frame, gray, det, np.linalg.inv(to_orig), canvas, part_level, bg_level, norm_work
    )
