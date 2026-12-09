"""Find the part and bring it into a normalised pose.

Steps per image:
1. Grayscale + Otsu threshold → separate the part from the conveyor
   (automatic polarity: front light = bright part on a dark belt,
   backlight = dark part in front of a bright background).
2. Largest outer contour = part; ``minAreaRect`` gives position and angle.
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
from dataclasses import dataclass

import cv2
import numpy as np

from .config import LocalizationConfig


@dataclass
class PartDetection:
    contour: np.ndarray
    rect: tuple  # cv2.minAreaRect
    filled_mask: np.ndarray  # outer contour filled (including holes)
    part_mask: np.ndarray  # actual material (without holes)
    polarity: str  # "bright" | "dark" (part relative to background)
    complete: bool  # part lies completely inside the image
    area_ratio: float
    centroid: tuple[float, float]


@dataclass
class AlignedPart:
    frame: np.ndarray  # working image (BGR), basis for the visualisation
    bgr: np.ndarray  # aligned part (BGR)
    gray: np.ndarray  # aligned, uint8
    norm: np.ndarray  # aligned, float32, background≈0, part≈1
    filled_mask: np.ndarray  # aligned, uint8 0/255
    part_mask: np.ndarray  # aligned, uint8 0/255
    to_orig: np.ndarray  # 3×3: canvas coordinates → working image coordinates
    rect: tuple
    polarity: str
    part_level: float
    bg_level: float
    # Size of the part relative to the reference (linear, 1.0 = same size), measured by the fine
    # alignment. The aligned images are rendered at the reference size (up to
    # ``LocalizationConfig.max_scale_change``); geometry checks this value against its tolerance.
    size_ratio: float = 1.0
    scale_applied: float = 1.0  # part of size_ratio that was compensated in the rendering


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    scale = width / w
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (width, int(round(h * scale))), interpolation=interp)


def detect_part(gray: np.ndarray, cfg: LocalizationConfig) -> PartDetection | None:
    """Finds the largest part in the image (or ``None``)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    polarity = cfg.polarity
    if polarity == "auto":
        h, w = gray.shape
        b = max(2, int(0.04 * min(h, w)))
        border = np.concatenate([blur[:b].ravel(), blur[-b:].ravel(), blur[:, :b].ravel(), blur[:, -b:].ravel()])
        polarity = "dark" if np.median(border) > t else "bright"

    foreground = blur > t if polarity == "bright" else blur <= t
    binary = foreground.astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    area_ratio = area / float(gray.shape[0] * gray.shape[1])
    if area_ratio < cfg.min_part_area_ratio:
        return None

    x, y, bw, bh = cv2.boundingRect(contour)
    m = cfg.border_margin_px
    complete = x > m and y > m and x + bw < gray.shape[1] - m and y + bh < gray.shape[0] - m

    filled = np.zeros_like(gray)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    part_mask = cv2.bitwise_and(binary, filled)

    mom = cv2.moments(contour)
    centroid = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] else (x + bw / 2, y + bh / 2)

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


def _coarse_angle(rect: tuple) -> float:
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


def _warp(img: np.ndarray, to_canvas: np.ndarray, canvas: tuple[int, int], nearest=False, border_value=0):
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
    return np.clip((gray.astype(np.float32) - bg) / denom, -0.5, 1.5).astype(np.float32)


def _masked_median(gray: np.ndarray, mask: np.ndarray) -> float | None:
    """Median of a uint8 image inside a mask via a 256-bin histogram – same result as
    np.median (to ½ grey level) but several times faster on a Raspberry Pi."""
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


def _render_norm(gray, to_canvas, canvas, part_level, bg_level) -> np.ndarray:
    return _normalize(_warp(gray, to_canvas, canvas, border_value=int(bg_level)), bg_level, part_level)


def render(frame, gray, det, to_canvas, canvas, part_level, bg_level, size_ratio=1.0, scale_applied=1.0) -> AlignedPart:
    gray_c = _warp(gray, to_canvas, canvas, border_value=int(bg_level))
    bgr_c = _warp(frame, to_canvas, canvas, border_value=(int(bg_level),) * 3)
    filled_c = _warp(det.filled_mask, to_canvas, canvas, nearest=True)
    part_c = _warp(det.part_mask, to_canvas, canvas, nearest=True)
    return AlignedPart(
        frame=frame,
        bgr=bgr_c,
        gray=gray_c,
        norm=_normalize(gray_c, bg_level, part_level),
        filled_mask=filled_c,
        part_mask=part_c,
        to_orig=np.linalg.inv(to_canvas),
        rect=det.rect,
        polarity=det.polarity,
        part_level=part_level,
        bg_level=bg_level,
        size_ratio=float(size_ratio),
        scale_applied=float(scale_applied),
    )


def _search_patch(norm: np.ndarray, size: int = 96) -> np.ndarray:
    """Downscaled image on a square canvas; the canvas centre (= part centroid) maps
    exactly onto the patch centre, so rotations about the patch centre are exact."""
    h, w = norm.shape
    s = size / max(h, w)
    side = int(math.ceil(math.hypot(w, h) * s)) + 2
    src = cv2.GaussianBlur(np.clip(norm, 0, 1).astype(np.float32), (0, 0), max(0.5, 0.5 / s))  # anti-aliasing
    m = np.array([[s, 0, side / 2.0 - s * w / 2.0], [0, s, side / 2.0 - s * h / 2.0]], dtype=np.float64)
    return cv2.warpAffine(src, m, (side, side), flags=cv2.INTER_LINEAR)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _inner_region(reference_norm: np.ndarray) -> np.ndarray:
    """Interior of the reference part (outline filled, slightly eroded) – where the hole pattern is."""
    binary = (reference_norm > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def _outline_area(norm: np.ndarray) -> float:
    """Area inside the outer contour at the 50 % level between belt and part (sub-pixel contour)."""
    binary = (norm > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return float(max((cv2.contourArea(c) for c in contours), default=0.0))


# Below this size change the fine alignment stays rigid (rotation + shift): such small scale
# differences do not disturb the pixel-wise comparison (±0.5 % was measured to cause no false
# alarm without any compensation), and re-sampling every nominal part would only add noise and time.
SCALE_DEADBAND = 0.0025


def _rotate_canvas_image(img: np.ndarray, angle: float, mirror: bool) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(img, _canvas_rotation((w, h), angle, mirror)[:2], (w, h), flags=cv2.INTER_LINEAR)


_REF_CACHE: dict[tuple, tuple[np.ndarray, object]] = {}


def _ref_cached(reference: np.ndarray, key: str, build):
    """Per-reference precomputation (the reference image is fixed per model): computed once,
    reused for every inspected part. Keyed by object identity; the array itself is kept in
    the entry so its id cannot be reused while cached."""
    k = (id(reference), key)
    hit = _REF_CACHE.get(k)
    if hit is not None and hit[0] is reference:
        return hit[1]
    if len(_REF_CACHE) > 32:
        _REF_CACHE.clear()
    val = build()
    _REF_CACHE[k] = (reference, val)
    return val


def _rotation_bank(reference_norm: np.ndarray, patch: int = 72):
    """The small reference patch rotated by −0…−359° (1° steps), each row zero-mean and unit-length.

    ncc(rotate(img, a), ref) == ncc(img, rotate(ref, −a)) – the content fits into the square patch
    in every rotation – so the whole 360° search becomes ONE matrix–vector product instead of
    360 image rotations (a few ms instead of ~250 ms on a Raspberry Pi 3)."""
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
    norm: np.ndarray, reference_norm: np.ndarray, allow_mirror: bool = False, step: float = 4.0, mode: str = "full"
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

    def unit(v):
        v = v.ravel().astype(np.float32)
        v = v - v.mean()
        return v / (float(np.linalg.norm(v)) + 1e-9)

    w = max(1, int(round(step)))
    candidates = []
    for mirror in (False, True) if allow_mirror else (False,):
        scores = bank @ unit(cv2.flip(img, 1) if mirror else img)  # score per angle 0…359
        if mode == "full":
            ext = np.concatenate([scores[-w:], scores, scores[:w]])
            win = np.lib.stride_tricks.sliding_window_view(ext, 2 * w + 1).max(axis=1)
            idx = np.flatnonzero(scores >= win)  # local maxima (circular)
        else:  # "flip": only around 0° and 180°
            idx = [int(max(range(-w, w + 1), key=lambda d: scores[(base + d) % 360]) + base) % 360 for base in (0, 180)]
        candidates += [(float(scores[i]), float(i), mirror) for i in idx]
    best_coarse = max(sc for sc, _, _ in candidates)
    candidates = sorted([cd for cd in candidates if cd[0] >= best_coarse - 0.15], reverse=True)[:8]

    region = _ref_cached(reference_norm, "region", lambda: _inner_region(reference_norm))
    ref_full = _ref_cached(reference_norm, "clip", lambda: np.clip(reference_norm, 0, 1))
    ref_vals = _ref_cached(reference_norm, "clip_region", lambda: ref_full[region] if region.any() else ref_full)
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

    to_canvas = _coarse_matrix(det, canvas)
    if reference_norm is None:
        return render(frame, gray, det, to_canvas, canvas, part_level, bg_level)

    # Intermediate steps only need the normalised grey image; colour image and masks are
    # rendered once, at the end (saves 2 × 3 full-canvas warps per part on a small Pi).
    norm = _render_norm(gray, to_canvas, canvas, part_level, bg_level)

    # In which rotation (0–360°, optionally mirrored) does the part match the reference?
    angle, mirror = 0.0, False
    if cfg.rotation_search in ("full", "flip") or cfg.allow_mirror:
        mode = cfg.rotation_search if cfg.rotation_search in ("full", "flip") else "flip"
        angle, mirror, _ = find_rotation(norm, reference_norm, cfg.allow_mirror, mode=mode)
        if cfg.rotation_search == "off" and not mirror:
            angle = 0.0
    if angle % 360 != 0 or mirror:
        to_canvas = _canvas_rotation(canvas, angle, mirror) @ to_canvas
        norm = _render_norm(gray, to_canvas, canvas, part_level, bg_level)

    if cfg.use_ecc_refine:
        datum = _ref_cached(reference_norm, f"datum_{cfg.ecc_datum}", lambda: _use_outline_datum(cfg, reference_norm))
        size_guess = 1.0
        if cfg.max_scale_change > 0:  # size of the part relative to the reference, from the outline area
            ref_area = _ref_cached(reference_norm, "outline_area", lambda: _outline_area(reference_norm))
            size_guess = math.sqrt(_outline_area(norm) / ref_area) if ref_area > 0 else 1.0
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
            cfg.max_scale_change,
            size_guess,
        )
        if refined is not None:
            return refined
    return render(frame, gray, det, to_canvas, canvas, part_level, bg_level)


def _use_outline_datum(cfg: LocalizationConfig, reference_norm: np.ndarray) -> bool:
    """Align on the outer contour only (datum edges) – except for round outlines,
    which carry no rotation information; then the holes must be used as well."""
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
    return circularity < 0.9


def _similarity(warp: np.ndarray, centre: tuple[float, float], max_change: float) -> tuple[np.ndarray, float, float]:
    """Closest similarity transform (rotation + uniform scale + shift) to an affine ECC result.

    → (2×3 warp, measured scale, applied scale). The scale is the geometric mean of the two axis
    scales (√det); shear and unequal axis scales are dropped. The applied scale is limited to
    1 ± ``max_change``; the shift is chosen so that the canvas centre (part centroid) maps to the
    same place as with the affine result."""
    a = warp[:, :2].astype(np.float64)
    s = math.sqrt(max(float(np.linalg.det(a)), 1e-9))
    theta = math.atan2(a[1, 0] - a[0, 1], a[0, 0] + a[1, 1])
    applied = min(max(s, 1.0 - max_change), 1.0 + max_change)
    r = applied * np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    c = np.array(centre, np.float64)
    t = a @ c + warp[:, 2].astype(np.float64) - r @ c
    return np.hstack([r, t[:, None]]), s, applied


def _ecc_refine(
    frame,
    gray,
    det,
    norm,
    to_canvas,
    canvas,
    ref,
    part_level,
    bg_level,
    outline_datum=False,
    max_scale_change=0.0,
    size_guess=1.0,
):
    # Registration on the smoothed shape only. Surface texture such as brushed metal
    # rotates with the part and would otherwise bias the result.
    # outline_datum=True: only the filled outer contour is used (like datum edges on a
    # drawing), so a displaced hole cannot pull the alignment and hide its own offset.
    # The grey values at the edge are kept (sub-pixel information); only the interior,
    # at least 2 px away from any edge, is flattened to 1 to remove texture.
    def shape(img):
        img = np.clip(img, 0, 1).astype(np.float32)
        binary = (img > 0.5).astype(np.uint8)
        if outline_datum:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                binary = np.zeros_like(binary)
                cv2.drawContours(binary, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
        interior = cv2.erode(binary, np.ones((5, 5), np.uint8)) > 0
        out = np.where(
            interior, 1.0, img if not outline_datum else np.where(binary > 0, np.maximum(img, 0.5 * binary), img)
        )
        return cv2.GaussianBlur(out.astype(np.float32), (0, 0), 1.0)

    # ECC on the half-resolution image (4× fewer pixels). The smoothed edge image keeps
    # sub-pixel information – a second pass at full resolution was measured to bring no
    # accuracy gain (0.155 vs 0.156 px) but doubled the time.
    def half(x: np.ndarray) -> np.ndarray:
        return cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)

    tmpl_half = _ref_cached(ref, f"ecc_tmpl_{outline_datum}", lambda: half(shape(ref)))  # fixed per model
    img = shape(norm)
    warp = np.eye(2, 3, dtype=np.float32)
    # Scale compensation: if the part is clearly larger/smaller than the reference (camera distance,
    # part height, thermal drift of the mount), the ECC estimates a full affine transform, started
    # from the size estimated from the outline area, and it is reduced to a similarity below.
    scaled = max_scale_change > 0 and abs(size_guess - 1) > SCALE_DEADBAND
    motion = cv2.MOTION_AFFINE if scaled else cv2.MOTION_EUCLIDEAN
    if scaled:
        c = (canvas[0] / 4.0, canvas[1] / 4.0)  # canvas centre at half resolution
        k = size_guess
        warp = np.array([[k, 0, (1 - k) * c[0]], [0, k, (1 - k) * c[1]]], np.float32)
    try:
        _, warp = cv2.findTransformECC(
            tmpl_half,
            half(img),
            warp,
            motion,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
            None,
            3,
        )
        warp[:, 2] *= 2.0
    except cv2.error:
        return None
    size_ratio, applied = size_guess, 1.0
    w = warp.astype(np.float64)
    if scaled:
        w, size_ratio, applied = _similarity(w, (canvas[0] / 2.0, canvas[1] / 2.0), max_scale_change)
    # Plausibility check: only accept small corrections
    # (shift of the canvas centre; a pure scale about the centre needs (1 − s)·centre)
    shift = float(np.hypot(w[0, 2] + (applied - 1) * canvas[0] / 2.0, w[1, 2] + (applied - 1) * canvas[1] / 2.0))
    angle = abs(math.degrees(math.atan2(w[1, 0], w[0, 0])))
    if shift > 0.1 * canvas[0] or angle > 5 or abs(size_ratio - 1) > 0.25:
        return None
    w3 = np.vstack([w, [0, 0, 1]])
    # ECC: aligned(W·x) ≈ ref(x)  →  canvas→original = inv(to_canvas) · W
    to_orig = np.linalg.inv(to_canvas) @ w3
    return render(frame, gray, det, np.linalg.inv(to_orig), canvas, part_level, bg_level, size_ratio, applied)
