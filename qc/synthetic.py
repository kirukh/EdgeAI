"""Synthetic part images for development, tests and the simulator.

Generates metal plates with holes on a conveyor belt – either with front
light ("front") or backlight ("back", light source below the belt) –
including the typical defects from the project description.

The images do not replace real photos, but they make it possible to test the
complete pipeline (learn → inspect → visualise) without hardware and to
compare the methods systematically.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Dimensions in pixels relative to a 640 px wide image
PART_TYPES: dict[str, dict[str, Any]] = {
    "A": {  # metal plate with two holes
        "size": (300, 170),
        "holes": [
            {"shape": "circle", "x": -90, "y": 0, "r": 17},
            {"shape": "circle", "x": 80, "y": 28, "r": 17},
        ],
    },
    "B": {  # metal plate with two different cut-outs
        "size": (300, 170),
        "holes": [
            {"shape": "circle", "x": -85, "y": 18, "r": 22},
            {"shape": "rect", "x": 72, "y": -28, "w": 58, "h": 22},
        ],
    },
    "C": {  # equilateral triangle with three holes (one smaller → orientation is unique)
        "outline": [(-135, 78), (135, 78), (0, -156)],
        "holes": [
            {"shape": "circle", "x": -72, "y": 42, "r": 15},
            {"shape": "circle", "x": 72, "y": 42, "r": 15},
            {"shape": "circle", "x": 0, "y": -80, "r": 10},
        ],
    },
    "D": {  # square plate with four holes (one hole offset → orientation is unique)
        "size": (220, 220),
        "holes": [
            {"shape": "circle", "x": -65, "y": -65, "r": 14},
            {"shape": "circle", "x": 65, "y": -65, "r": 14},
            {"shape": "circle", "x": 65, "y": 65, "r": 14},
            {"shape": "circle", "x": -40, "y": 65, "r": 14},
        ],
    },
    "E": {  # milled plate: rounded corners (radius 14) and a deburred edge (chamfer 3 px wide)
        "size": (300, 180),
        "corner_radius": 14,
        "chamfer": 3,
        "holes": [
            {"shape": "circle", "x": -90, "y": -20, "r": 16},
            {"shape": "circle", "x": 85, "y": 30, "r": 16},
        ],
    },
}


def outline_of(spec: dict[str, Any]) -> np.ndarray:
    """Outline polygon of a part type in local coordinates (centre = 0,0)."""
    if "outline" in spec:
        return np.array(spec["outline"], np.float64)
    pw, ph = spec["size"]
    return np.array(
        [[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]], np.float64
    )


def _random_inside(
    rng: np.random.Generator,
    poly: np.ndarray,
    margin: float,
    extra_ok: Callable[[float, float], bool] = lambda _x, _y: True,
) -> tuple[float, float]:
    """Random point inside the polygon with at least ``margin`` px distance to the edge."""
    cnt = poly.astype(np.float32).reshape(-1, 1, 2)
    (x0, y0), (x1, y1) = poly.min(0), poly.max(0)
    for _ in range(500):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if cv2.pointPolygonTest(cnt, (float(x), float(y)), True) >= margin and extra_ok(x, y):
            return float(x), float(y)
    return float(poly[:, 0].mean()), float(poly[:, 1].mean())


DEFECTS = ["missing", "blind", "position", "diameter", "extra", "scratch", "stain", "corner"]
# Edge defects of milled/deburred parts (not part of the random defects of the simulator)
EDGE_DEFECTS = ["radius", "rough_edge", "chamfer", "hole_burr"]

DEFECT_LABELS = {
    "missing": "Hole missing",
    "blind": "Hole not drilled through",
    "position": "Hole mispositioned",
    "diameter": "Wrong hole diameter",
    "extra": "Extra hole",
    "scratch": "Scratch",
    "stain": "Discoloration/rust",
    "corner": "Damaged corner",
    "radius": "Wrong corner radius",
    "rough_edge": "Rough milled edge",
    "chamfer": "Deburred too deep",
    "hole_burr": "Burr in a hole",
}


@dataclass
class PartInstance:
    """A synthetic part: outline, holes and optional surface defects in local coordinates."""

    type_name: str
    outline: np.ndarray  # outline polygon (local coordinates)
    holes: list[dict[str, Any]]  # through holes
    blind_holes: list[dict[str, Any]] = field(default_factory=list)
    scratches: list[dict[str, Any]] = field(default_factory=list)
    stains: list[dict[str, Any]] = field(default_factory=list)
    corner_cut: float = 0.0
    corner_idx: int = 0
    defect: str | None = None
    texture_seed: int = 0
    # per outline corner (empty = sharp corners)
    corner_radii: list[float] = field(default_factory=list)
    chamfer: float = 0.0  # width of the deburred band along the outer edge (px)
    # defects of the edge: rough stretch {"corner": i, "amp": px} / deeper chamfer {"x", "y",
    # "radius", "width"}
    rough_edge: dict[str, Any] | None = None
    chamfer_defect: dict[str, Any] | None = None
    burrs: list[dict[str, Any]] = field(default_factory=list)  # material left standing into a hole


def _edge_defect(part: PartInstance, defect: str, rng: np.random.Generator) -> None:
    """Defects of milled/deburred edges (``EDGE_DEFECTS``)."""
    poly = part.outline
    if defect == "radius":  # one corner milled with a clearly different radius
        i, r = int(rng.integers(len(poly))), part.corner_radii[0]
        part.corner_radii[i] = (
            r + rng.uniform(7, 11) if r < 12 or rng.random() < 0.5 else r - rng.uniform(7, 10)
        )
    elif defect == "rough_edge":  # chatter marks: the edge after one corner is jagged
        part.rough_edge = {
            "corner": int(rng.integers(len(poly))),
            "amp": float(rng.uniform(1.6, 2.4)),
        }
    elif defect == "chamfer":  # deburred too deep along a stretch of the edge
        i = int(rng.integers(len(poly)))
        mid = (poly[i] + poly[(i + 1) % len(poly)]) / 2
        part.chamfer_defect = {
            "x": float(mid[0]),
            "y": float(mid[1]),
            "radius": float(rng.uniform(40, 60)),
            "width": part.chamfer + float(rng.uniform(4, 6)),
        }
    elif defect == "hole_burr":  # a burr at the rim of a drilled hole, ~3 px into the hole
        h = part.holes[int(rng.integers(len(part.holes)))]
        r = h.get("r", min(h.get("w", 20), h.get("h", 20)) / 2)
        ang, size = rng.uniform(0, 2 * math.pi), float(rng.uniform(3.5, 4.5))
        d = r + size - float(rng.uniform(2.8, 3.4))  # how far the burr reaches into the hole
        part.burrs.append(
            {"x": h["x"] + d * math.cos(ang), "y": h["y"] + d * math.sin(ang), "r": size}
        )


def make_part(
    type_name: str = "A", defect: str | None = None, rng: np.random.Generator | None = None
) -> PartInstance:
    """Synthetic part of a type.

    Optionally with one defect (see ``DEFECTS``), with small natural variation.
    """
    rng = rng or np.random.default_rng()
    spec = PART_TYPES[type_name]
    holes = copy.deepcopy(spec["holes"])
    # manufacturing scatter of good parts (sub-pixel up to ~1 px)
    for h in holes:
        h["x"] += rng.normal(0, 0.5)
        h["y"] += rng.normal(0, 0.5)
    poly = outline_of(spec)
    part = PartInstance(
        type_name, poly, holes, defect=defect, texture_seed=int(rng.integers(1 << 30))
    )
    part.corner_radii = [float(spec.get("corner_radius", 0.0))] * len(poly)
    part.chamfer = float(spec.get("chamfer", 0.0))

    if defect is None:
        return part
    idx = int(rng.integers(len(holes)))
    if defect == "missing":
        holes.pop(idx)
    elif defect == "blind":
        part.blind_holes.append(holes.pop(idx))
    elif defect == "position":
        # shift the hole 12–22 px, but keep it inside the part (≥ 6 px wall to the edge)
        h = holes[idx]
        r = h.get("r", max(h.get("w", 0), h.get("h", 0)) / 2)
        cnt = poly.astype(np.float32).reshape(-1, 1, 2)
        for _ in range(200):
            ang, d = rng.uniform(0, 2 * math.pi), rng.uniform(12, 22)
            x, y = h["x"] + d * math.cos(ang), h["y"] + d * math.sin(ang)
            if cv2.pointPolygonTest(cnt, (float(x), float(y)), True) >= r + 6:
                break
        h["x"], h["y"] = x, y
    elif defect == "diameter":
        f = rng.choice([0.7, 1.35])
        h = holes[idx]
        if h["shape"] == "circle":
            h["r"] *= f
        else:
            h["w"] *= f
            h["h"] *= f
    elif defect == "extra":
        x, y = _random_inside(
            rng, poly, 22, lambda x, y: all(math.hypot(x - h["x"], y - h["y"]) > 50 for h in holes)
        )
        holes.append({"shape": "circle", "x": x, "y": y, "r": 10})
    elif defect == "scratch":
        x, y = _random_inside(rng, poly, 25)
        ang = rng.uniform(0, math.pi)
        L = rng.uniform(60, 120)
        part.scratches.append(
            {"x": x, "y": y, "angle": ang, "length": L, "delta": rng.choice([-70, 60])}
        )
    elif defect == "stain":
        x, y = _random_inside(rng, poly, 25)
        part.stains.append({"x": x, "y": y, "rx": rng.uniform(14, 24), "ry": rng.uniform(9, 16)})
    elif defect == "corner":
        part.corner_cut = rng.uniform(26, 40)
        part.corner_idx = int(rng.integers(len(poly)))
    elif defect in EDGE_DEFECTS:
        _edge_defect(part, defect, rng)
    else:
        raise ValueError(f"Unknown defect: {defect}")
    return part


def edge_polygon(part: PartInstance, rng: np.random.Generator) -> np.ndarray:
    """Outline with rounded corners (``corner_radii``) and, for a rough edge, a jagged stretch."""
    poly, n = part.outline, len(part.outline)
    radii = part.corner_radii or [0.0] * n
    pts: list[np.ndarray] = []
    for i in range(n):
        v, prv, nxt = poly[i], poly[i - 1], poly[(i + 1) % n]
        r = radii[i]
        if r > 0.5:
            u1, u2 = (prv - v) / np.linalg.norm(prv - v), (nxt - v) / np.linalg.norm(nxt - v)
            half = math.acos(float(np.clip(u1 @ u2, -1, 1))) / 2
            t = r / math.tan(half)  # distance vertex → tangent points
            centre = v + (u1 + u2) / np.linalg.norm(u1 + u2) * r / math.sin(half)
            a0, a1 = v + u1 * t - centre, v + u2 * t - centre
            ang0, ang1 = math.atan2(a0[1], a0[0]), math.atan2(a1[1], a1[0])
            d = (ang1 - ang0 + math.pi) % (2 * math.pi) - math.pi  # the short way round
            pts += [
                centre + r * np.array([math.cos(ang0 + d * k / 12), math.sin(ang0 + d * k / 12)])
                for k in range(13)
            ]
        else:
            pts.append(v.astype(np.float64))
        # jagged stretch on the edge to the next corner
        if part.rough_edge and part.rough_edge["corner"] == i:
            edge = nxt - v
            length = float(np.linalg.norm(edge))
            normal = np.array([-edge[1], edge[0]]) / length
            for s in np.arange(0.3 * length, 0.7 * length, 3.0):
                pts.append(
                    v + edge * s / length + normal * rng.uniform(-1, 1) * part.rough_edge["amp"]
                )
    return np.array(pts, np.float64)


def _draw_hole(
    img: np.ndarray,
    h: dict[str, Any],
    cx: float,
    cy: float,
    value: float,
    thickness: int = cv2.FILLED,
) -> None:
    """Draw hole ``h`` of a part centred at (cx, cy); 8× sub-pixel precision via ``shift=3``."""
    if h["shape"] == "circle":
        cv2.circle(
            img,
            (int(round((cx + h["x"]) * 8)), int(round((cy + h["y"]) * 8))),
            int(round(h["r"] * 8)),
            value,
            thickness,
            cv2.LINE_AA,
            shift=3,
        )
    else:
        x0, y0 = cx + h["x"] - h["w"] / 2, cy + h["y"] - h["h"] / 2
        pts = (
            np.array([[x0, y0], [x0 + h["w"], y0], [x0 + h["w"], y0 + h["h"]], [x0, y0 + h["h"]]])
            * 8
        )
        pts = pts.round().astype(np.int32)
        if thickness == cv2.FILLED:
            cv2.fillPoly(img, [pts], value, cv2.LINE_AA, shift=3)
        else:
            cv2.polylines(img, [pts], True, value, thickness, cv2.LINE_AA, shift=3)


Layers = tuple[np.ndarray, np.ndarray, tuple[float, float]]  # colour layer, alpha, centre


def render_layers(part: PartInstance, lighting: str, scale: float = 1.0) -> Layers:
    """Renders the part in local coordinates → (colour layer, alpha, centre)."""
    pad = 50
    ext = np.abs(part.outline).max(0)
    W, H = int(2 * ext[0] + 2 * pad), int(2 * ext[1] + 2 * pad)
    cx, cy = W / 2, H / 2
    rng = np.random.default_rng(part.texture_seed)
    # (burrs are drawn into the holes below)
    plain = not (any(part.corner_radii) or part.rough_edge)
    poly = (
        part.outline if plain else edge_polygon(part, np.random.default_rng(part.texture_seed + 1))
    )

    alpha: np.ndarray = np.zeros((H, W), np.float32)
    pts = poly + np.array([cx, cy])  # shift the polygon (NumPy vector addition)
    cv2.fillPoly(alpha, [(pts * 8).round().astype(np.int32)], 1.0, cv2.LINE_AA, shift=3)
    if part.corner_cut:
        # chip off the corner: triangle between the vertex and points on both adjacent edges
        c, i, n = part.corner_cut, part.corner_idx, len(pts)
        v, prv, nxt = pts[i], pts[i - 1], pts[(i + 1) % n]
        a = v + c * (prv - v) / np.linalg.norm(prv - v)
        b = v + c * (nxt - v) / np.linalg.norm(nxt - v)
        out = v + 3 * (v - (a + b) / 2) / max(1e-6, np.linalg.norm(v - (a + b) / 2))
        cv2.fillPoly(alpha, [np.array([a, out, b]).round().astype(np.int32)], 0.0)
    for h in part.holes:
        _draw_hole(alpha, h, cx, cy, 0.0)
    for b in part.burrs:
        _draw_hole(alpha, {"shape": "circle", **b}, cx, cy, 1.0)

    if lighting == "front":
        base = np.array([182, 178, 172], np.float32)  # BGR, slightly bluish metal
        streaks: np.ndarray = rng.normal(0, 7, (H, 1)).astype(np.float32)
        streaks = cv2.GaussianBlur(np.repeat(streaks, W, axis=1), (1, 3), 0)
        grad = np.linspace(-10, 10, W, dtype=np.float32)[None, :]
        tex = streaks + grad + rng.normal(0, 3, (H, W)).astype(np.float32)
    else:
        base = np.array([58, 56, 54], np.float32)
        tex = rng.normal(0, 3, (H, W)).astype(np.float32)
    layer: np.ndarray = base[None, None, :] + tex[:, :, None]

    m: np.ndarray
    # deburred band along the outer edge: reflects the light differently
    if part.chamfer or part.chamfer_defect:
        solid = np.zeros((H, W), np.float32)
        cv2.fillPoly(solid, [(pts * 8).round().astype(np.int32)], 1.0, cv2.LINE_AA, shift=3)
        depth = cv2.distanceTransform((solid > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        width = np.full((H, W), part.chamfer, np.float32)
        if part.chamfer_defect:
            cd = part.chamfer_defect
            yy, xx = np.mgrid[0:H, 0:W]
            width[np.hypot(xx - cx - cd["x"], yy - cy - cd["y"]) < cd["radius"]] = cd["width"]
        band = np.clip(width - depth + 0.5, 0, 1) * (solid > 0.5)
        layer = layer + (30 if lighting == "front" else 8) * band[:, :, None]

    for h in part.blind_holes:
        m = np.zeros((H, W), np.float32)
        _draw_hole(m, h, cx, cy, 1.0)
        rim = np.zeros((H, W), np.float32)
        _draw_hole(rim, h, cx, cy, 1.0, thickness=3)
        if lighting == "front":
            layer = layer * (1 - 0.30 * m[:, :, None])  # bottom of the blind hole slightly darker
            layer = layer * (1 - 0.45 * rim[:, :, None])  # shadow ring at the hole edge
        else:
            layer = layer + 6 * m[:, :, None]

    for s in part.scratches:
        dx, dy = math.cos(s["angle"]) * s["length"] / 2, math.sin(s["angle"]) * s["length"] / 2
        m = np.zeros((H, W), np.float32)
        p1 = (int(cx + s["x"] - dx), int(cy + s["y"] - dy))
        p2 = (int(cx + s["x"] + dx), int(cy + s["y"] + dy))
        cv2.line(m, p1, p2, 1.0, 2, cv2.LINE_AA)
        d = s["delta"] if lighting == "front" else s["delta"] * 0.15
        layer = layer + d * m[:, :, None]

    for s in part.stains:
        m = np.zeros((H, W), np.float32)
        cv2.ellipse(
            m,
            (int(cx + s["x"]), int(cy + s["y"])),
            (int(s["rx"]), int(s["ry"])),
            20,
            0,
            360,
            1.0,
            cv2.FILLED,
        )
        m = cv2.GaussianBlur(m, (0, 0), 4)
        rust = (
            np.array([40, 80, 150], np.float32)
            if lighting == "front"
            else np.array([45, 50, 60], np.float32)
        )
        layer = layer * (1 - 0.8 * m[:, :, None]) + rust[None, None, :] * 0.8 * m[:, :, None]

    layer = np.clip(layer, 0, 255)
    if scale != 1.0:
        W2, H2 = int(W * scale), int(H * scale)
        layer = cv2.resize(layer, (W2, H2), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(alpha, (W2, H2), interpolation=cv2.INTER_LINEAR)
        cx, cy = cx * scale, cy * scale
    return layer, alpha, (cx, cy)


def belt_background(size: tuple[int, int], lighting: str, rng: np.random.Generator) -> np.ndarray:
    """Belt or backlight background with slight noise."""
    w, h = size
    if lighting == "front":
        base = np.array([44, 46, 48], np.float32)
        noise = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), 1.2)
    else:
        base = np.array([236, 236, 234], np.float32)
        noise = rng.normal(0, 2, (h, w)).astype(np.float32)
    out: np.ndarray = np.clip(base[None, None, :] + noise[:, :, None], 0, 255)
    return out


@dataclass(frozen=True)
class CameraEffects:
    """Optional image degradations for robustness tests; all are off by default.

    They model effects that commonly hide small defects on a production line:
    motion blur, defocus and specular reflections on machined metal.
    """

    motion_blur_px: int = 0  # length of a horizontal motion-blur kernel (0 = off)
    defocus_sigma: float = 0.0  # Gaussian defocus in px (0 = off)
    glare_strength: float = 0.0  # brightness of a specular highlight on the part (0 = off)

    def apply(
        self, frame: np.ndarray, part_mask: np.ndarray | None, rng: np.random.Generator
    ) -> np.ndarray:
        """Returns ``frame`` (float, BGR) with the enabled effects applied."""
        if self.defocus_sigma > 0:
            frame = cv2.GaussianBlur(frame, (0, 0), float(self.defocus_sigma))
        if self.motion_blur_px > 1:
            k = int(self.motion_blur_px) | 1  # odd kernel length, so the blur stays centred
            frame = cv2.filter2D(frame, -1, np.full((1, k), 1.0 / k, np.float32))
        if self.glare_strength > 0 and part_mask is not None:
            h, w = part_mask.shape
            glare = np.zeros((h, w), np.float32)
            centre = (int(rng.uniform(0.2, 0.8) * w), int(rng.uniform(0.2, 0.8) * h))
            axes = (
                max(8, int(rng.uniform(0.04, 0.12) * w)),
                max(6, int(rng.uniform(0.03, 0.09) * h)),
            )
            cv2.ellipse(glare, centre, axes, rng.uniform(0, 180), 0, 360, 1.0, cv2.FILLED)
            # only on the part
            glare = cv2.GaussianBlur(glare, (0, 0), max(axes) / 3.0) * part_mask
            frame = frame + np.clip(glare[:, :, None] * float(self.glare_strength), 0, 255)
        return frame


def compose(
    part: PartInstance | None,
    pose: tuple[float, float, float],
    lighting: str = "front",
    frame_size: tuple[int, int] = (640, 480),
    rng: np.random.Generator | None = None,
    layers: Layers | None = None,
    background: np.ndarray | None = None,
    noise: np.ndarray | None = None,
    effects: CameraEffects | None = None,
) -> np.ndarray:
    """Places the part (pose: cx, cy, angle in degrees) on the belt and simulates camera effects.

    ``noise``: pre-generated sensor noise (σ = 2.5) – the simulator reuses a few frames of it,
    because drawing new random numbers is the slowest step of a frame.
    """
    rng = rng or np.random.default_rng()
    w, h = frame_size
    scale = w / 640.0
    frame = (
        background.copy() if background is not None else belt_background(frame_size, lighting, rng)
    )
    part_mask = None
    if part is not None:
        layer, alpha, (lcx, lcy) = (
            layers if layers is not None else render_layers(part, lighting, scale)
        )
        cx, cy, ang = pose
        M = cv2.getRotationMatrix2D((lcx, lcy), ang, 1.0)
        M[0, 2] += cx * scale - lcx
        M[1, 2] += cy * scale - lcy
        lw = cv2.warpAffine(layer, M, (w, h), flags=cv2.INTER_LINEAR)
        aw = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR)[:, :, None]
        frame = frame * (1 - aw) + lw * aw
        part_mask = aw[:, :, 0]

    gain = rng.uniform(0.95, 1.05)  # small lighting fluctuation
    if noise is None:
        noise = rng.normal(0, 2.5, frame.shape).astype(np.float32)
    frame = frame * gain + noise
    frame = cv2.GaussianBlur(np.clip(frame, 0, 255), (0, 0), 0.6)
    if effects is not None:
        frame = effects.apply(frame, part_mask, rng)
    out: np.ndarray = np.clip(frame, 0, 255).astype(np.uint8)
    return out


def random_pose(
    rng: np.random.Generator,
    allow_flip: bool = True,
    jitter: float = 30,
    max_angle: float = 8,
    any_angle: bool = False,
) -> tuple[float, float, float]:
    """Random position/rotation on the belt.

    ``any_angle`` = parts arrive in any rotation (0–360°).
    """
    if any_angle:
        ang = rng.uniform(0, 360)
    else:
        ang = rng.uniform(-max_angle, max_angle) + (
            180 if allow_flip and rng.random() < 0.5 else 0
        )
    return (
        320 + rng.uniform(-jitter, jitter),
        240 + rng.uniform(-jitter * 0.7, jitter * 0.7),
        ang,
    )


def random_shot(
    part_type: str,
    defect: str | None,
    lighting: str,
    rng: np.random.Generator,
    any_angle: bool = False,
    effects: CameraEffects | None = None,
) -> np.ndarray:
    """One camera image of a random part of ``part_type`` (``defect`` None = good part)."""
    # drawn before the pose: keeps seeded datasets unchanged
    part = make_part(part_type, defect, rng)
    return compose(part, random_pose(rng, any_angle=any_angle), lighting, rng=rng, effects=effects)


def generate_dataset(
    out_dir: str | Path,
    part_type: str = "A",
    lighting: str = "front",
    n_train: int = 15,
    n_test_good: int = 20,
    n_per_defect: int = 5,
    seed: int = 0,
    any_angle: bool = False,
    effects: CameraEffects | None = None,
) -> Path:
    """Writes train/ (good parts only) and test/ok, test/nok/<defect> as PNG."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)

    def write(folder: Path, name: str, defect: str | None) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        image = random_shot(part_type, defect, lighting, rng, any_angle, effects)
        cv2.imwrite(str(folder / name), image)

    for i in range(n_train):
        write(out / "train", f"good_{i:03d}.png", None)
    for i in range(n_test_good):
        write(out / "test" / "ok", f"good_{i:03d}.png", None)
    for d in DEFECTS:
        for i in range(n_per_defect):
            write(out / "test" / "nok" / d, f"{d}_{i:03d}.png", d)
    return out
