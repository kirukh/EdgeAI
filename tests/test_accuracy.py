"""Measuring accuracy under real-world conditions.

Uneven light, burrs in holes, overexposed reflections.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from qc import synthetic as S
from qc.config import LocalizationConfig, MethodConfig
from qc.methods.geometry import find_holes
from qc.model import QCModel

H, W = 480, 640
# 30 % more light on the right
LIGHT = (0.85 + 0.3 * np.mgrid[0:H, 0:W][1].astype(np.float32) / W)[..., None]


def scatter(local: bool) -> tuple[float, float]:
    """Same part at 16 places/angles under the brightness gradient.

    (hole position, diameter) scatter in px.
    """
    rng = np.random.default_rng(1)
    part = S.make_part("E", None, rng)
    layers = S.render_layers(part, "front", 1.0)
    bg = S.belt_background((W, H), "front", rng)

    def shot(pose, seed):
        noise = np.random.default_rng(seed).normal(0, 2.5, (H, W, 3)).astype(np.float32)
        img = S.compose(
            part,
            pose,
            "front",
            rng=np.random.default_rng(seed),
            layers=layers,
            background=bg,
            noise=noise,
        )
        return np.clip(img * LIGHT, 0, 255).astype(np.uint8)

    poses = [
        (320 + dx, 240 + dy, a) for dx in (-80, 80) for dy in (-50, 50) for a in (0, 30, 150, 200)
    ]
    loc = LocalizationConfig(shading_correction=local)
    m = QCModel.train(
        "p", [shot(p, i) for i, p in enumerate(poses[:8])], loc, MethodConfig(methods=["geometry"])
    )
    pos, dia = [], []
    for i, p in enumerate(poses):
        hs = sorted(find_holes(m.align(shot(p, 100 + i)), 40)[0], key=lambda h: h.cx)
        pos.append([hs[0].cx, hs[0].cy])
        dia.append(hs[0].eq_d)
    return float(np.hypot(*np.std(pos, axis=0))), float(np.std(dia))


def test_uneven_light_no_longer_moves_the_edges():
    pos_global, dia_global = scatter(local=False)
    pos_local, dia_local = scatter(local=True)
    assert pos_global > 0.1 and pos_local < 0.03, (pos_global, pos_local)
    # local hole levels: also without the local part normalisation
    assert dia_local < 0.03, dia_local
    assert dia_global < 0.03, dia_global


def test_burr_in_a_hole_is_found_at_its_hole():
    rng = np.random.default_rng(11)

    def frame(defect=None):
        return S.compose(S.make_part("E", defect, rng), S.random_pose(rng), "front", rng=rng)

    m = QCModel.train("p", [frame() for _ in range(15)], LocalizationConfig(), MethodConfig())
    results = [m.inspect(frame("hole_burr"), False) for _ in range(10)]
    assert sum(r.status == "NOK" for r in results) >= 9
    assert all(
        d.detail.startswith("cut-out") for r in results for d in r.defects if d.method == "edge"
    )


def test_overexposed_reflections_are_reported_by_the_drift_monitor():
    from qc.config import DriftConfig
    from qc.drift import DriftMonitor
    from qc.model import measure

    rng = np.random.default_rng(2)
    img = S.compose(S.make_part("A", None, rng), (320, 240, 0), "front", rng=rng)
    m = QCModel.train("p", [img] * 4, LocalizationConfig(), MethodConfig(methods=["geometry"]))
    assert m.baseline["clipped"] == 0.0
    shiny = img.copy()
    shiny[200:260, 250:390] = 255  # a reflection on the part
    a = m.align(shiny)
    assert measure(a)["clipped"] > 5.0
    mon = DriftMonitor(DriftConfig(window=4))
    mon.reset(m.baseline)
    for _ in range(4):
        mon.update(measure(a))
    assert any("Overexposed" in w for w in mon.state()["warnings"])


def test_models_taught_before_keep_their_measuring(tmp_path):
    """Global brightness levels and the old edge-band geometry.

    Models saved before these changes keep working this way.
    """
    rng = np.random.default_rng(4)
    frames = [
        S.compose(S.make_part("E", None, rng), S.random_pose(rng), "front", rng=rng)
        for _ in range(6)
    ]
    m = QCModel.train(
        "Old", frames, LocalizationConfig(), MethodConfig(methods=["geometry", "edge"])
    )
    m.save(tmp_path)
    meta_path = tmp_path / "Old" / "meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["localization"]["shading_correction"]
    del meta["methods"]["edge"]["surface"]
    meta_path.write_text(json.dumps(meta))
    old = QCModel.load(tmp_path / "Old")
    assert old.loc_cfg.shading_correction is False
    assert old.methods["edge"].surface == (9.0, 12.0, 14.0)
    fresh = QCModel.train("New", frames, LocalizationConfig(), MethodConfig(methods=["edge"]))
    assert fresh.loc_cfg.shading_correction is True and fresh.methods["edge"].surface == (
        14.0,
        18.0,
        20.0,
    )


@pytest.mark.parametrize("width", [8.0, 11.0, 14.0])
def test_wide_chamfers_are_found(width):
    """The surface the edge band is compared with lies 14–18 px inside.

    Beyond even a wide chamfer.
    """
    rng = np.random.default_rng(11)

    def frame(chamfer=None):
        p = S.make_part("E", None, rng)
        if chamfer:
            mid = (p.outline[1] + p.outline[2]) / 2
            p.chamfer_defect = {
                "x": float(mid[0]),
                "y": float(mid[1]),
                "radius": 55.0,
                "width": chamfer,
            }
        return S.compose(p, S.random_pose(rng), "front", rng=rng)

    m = QCModel.train("p", [frame() for _ in range(15)], LocalizationConfig(), MethodConfig())
    assert sum(m.inspect(frame(width), False).status == "NOK" for _ in range(8)) >= 7
