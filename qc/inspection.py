"""Inspection of one part from several images (multi-shot majority vote).

Several images of the same part are taken while it passes the camera. Random false alarms
(dust, a reflection, sensor noise) affect only single images and are outvoted. To save time
on the Pi, a CLEARLY good first image (every method far inside its tolerance) is final.

With a stop-and-go belt (trigger mode ``still``) the shots show the resting part – they differ only
by sensor noise, lamp flicker and compression artefacts. A vote gains nothing there; instead the
shots are averaged into ONE image with less noise (``merge_still``), for teach-in and inspection.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .methods import METHOD_LABELS
from .model import InspectionResult, QCModel


def resting(positions: Sequence[tuple[float, float]], tolerance: float) -> int:
    """How many of the first shots show the part at the place of the first one.

    ``tolerance`` is a fraction of the image size.
    """
    p = np.asarray(positions, np.float64)
    if len(p) == 0:
        return 0
    moved = np.max(np.abs(p - p[0]), axis=1) >= tolerance
    return int(np.argmax(moved)) if moved.any() else len(p)


def merge_still(
    shots: list[np.ndarray], positions: Sequence[tuple[float, float]], tolerance: float
) -> list[np.ndarray]:
    """Shots of a resting part → one averaged image (noise ÷ √n).

    ``positions`` = part centre in every shot as a fraction of the image size. Only the shots up to
    the first movement are averaged (the part may start moving again); if the part moved already in
    the second shot the shots are returned unchanged (they are then voted on as usual).
    """
    if len(shots) < 2 or len(positions) != len(shots):
        return shots
    n = resting(positions, tolerance)
    if n < 2:
        return shots
    mean = np.mean(np.stack(shots[:n]).astype(np.float32), axis=0)
    return [np.clip(np.rint(mean), 0, 255).astype(np.uint8)]


def assess(res: InspectionResult, levels: dict[str, float], low: float, high: float) -> None:
    """Margin, "unsure" flag and the plain-language reason of a result (in place).

    margin = the highest method score relative to the level at which that method decides
    (1.0 = exactly at the limit). Inside [``low``, ``high``) the part is marked unsure: it is still
    rated OK or NOK, but it lies so close to the limit that a second look is worthwhile.
    """
    if res.status not in ("OK", "NOK"):
        res.unsure, res.margin, res.reason = False, 0.0, "no complete part in the picture"
        return
    ratios = [(r.score / max(levels.get(r.method, 1.0), 1e-6), r) for r in res.method_results]
    res.margin, top = max(ratios, key=lambda x: x[0], default=(0.0, None))
    res.unsure = bool(low <= res.margin < high) and not res.rule_hit
    if res.status == "NOK":
        res.reason = "; ".join(dict.fromkeys(d.label for d in res.defects)) or "deviation"
    elif top is not None and res.unsure:
        method = METHOD_LABELS.get(top.method, top.method)
        res.reason = f"close to the limit: {method} {res.margin * 100:.0f} %"
    else:
        res.reason = ""


def vote(results: list[InspectionResult], tie_is_nok: bool = True) -> InspectionResult:
    """Majority vote over several shots of the same part (NO_PART shots do not count)."""
    statuses = [r.status for r in results]
    valid = [r for r in results if r.status != "NO_PART"]
    if not valid:
        rep = results[0]
    else:
        n_nok = sum(r.status == "NOK" for r in valid)
        nok = n_nok * 2 > len(valid) or (n_nok * 2 == len(valid) and tie_is_nok)
        if nok:  # the most clearly defective shot is shown
            rep = max((r for r in valid if r.status == "NOK"), key=lambda r: r.worst)
        else:
            rep = next(r for r in valid if r.status == "OK")
    rep.shots = statuses
    rep.time_ms = sum(r.time_ms for r in results)
    return rep


def inspect_part(
    model: QCModel, shots: list[np.ndarray], confirm_margin: float = 0.5, tie_is_nok: bool = True
) -> tuple[InspectionResult, int]:
    """→ (result, index of the shot it shows).

    The other shots are only evaluated when the first one is not clearly good (every method score
    below ``confirm_margin``).
    """
    first = model.inspect(shots[0])
    clear = first.ok and all(r.score < confirm_margin for r in first.method_results)
    results = (
        [first] if clear or len(shots) == 1 else [first, *(model.inspect(s) for s in shots[1:])]
    )
    res = vote(results, tie_is_nok)
    return res, next(i for i, r in enumerate(results) if r is res)
