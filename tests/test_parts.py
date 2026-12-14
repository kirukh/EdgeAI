"""Parts database, parts overview, "unsure" results and defects marked by hand."""

from __future__ import annotations

import math
import zipfile

import numpy as np
import pytest
from conftest import wait, web_client

from qc import synthetic as S
from qc.config import LocalizationConfig, MethodConfig
from qc.database import Database
from qc.inspection import assess
from qc.methods import MethodResult
from qc.model import InspectionResult, QCModel


# ------------------------------------------------------------------ database
def test_database_of_an_earlier_version_gets_the_new_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    from qc.database import SCHEMA

    old = SCHEMA.replace(
        ",\n    mm_per_px     REAL                    -- scale of the measurements (NULL = pixels "
        "only)",
        "",
    )
    assert "mm_per_px" not in old
    con.executescript(old)
    con.close()
    db = Database(path)
    pid = db.add_part({"time": "t", "model": "Plate", "status": "OK", "mm_per_px": 0.05})
    assert db.part(pid)["mm_per_px"] == 0.05


def test_database_filters_batches_and_export(tmp_path):
    db = Database(tmp_path / "qc.sqlite")
    rows = [
        ("Plate", "OK", 0),
        ("Plate", "NOK", 0),
        ("Plate", "OK", 1),
        ("Bracket", "NOK", 1),
        ("Bracket", "OK", 0),
    ]
    ids = [
        db.add_part(
            {
                "time": f"2026-12-01T10:00:0{i}",
                "model": m,
                "status": s,
                "unsure": u,
                "reason": "r",
                "defects": [],
            }
        )
        for i, (m, s, u) in enumerate(rows)
    ]
    assert ids == [1, 2, 3, 4, 5]
    assert db.parts()["counts"] == {"total": 5, "ok": 2, "nok": 1, "unsure": 2}
    assert [p["id"] for p in db.parts(model="Plate")["parts"]] == [3, 2, 1]  # newest first
    assert [p["id"] for p in db.parts(status="UNSURE")["parts"]] == [4, 3]
    # part 4 is unsure
    assert [p["id"] for p in db.parts(model="Bracket", status="NOK")["parts"]] == []
    assert {m["model"] for m in db.models()} == {"Plate", "Bracket"}
    db.set_feedback(2, "false_alarm")
    assert db.part(2)["feedback"] == "false_alarm"
    first = db.finish_batch("Monday", "monday.zip")
    db.add_part({"time": "2026-12-02T08:00:00", "model": "Plate", "status": "OK"})
    assert db.parts(batch="current")["counts"]["total"] == 1
    assert db.parts(batch=str(first))["counts"]["total"] == 5
    assert db.parts(batch="all")["counts"]["total"] == 6
    batches = db.batches()
    assert (
        batches[1]["name"] == "Monday"
        and batches[1]["archive"] == "monday.zip"
        and batches[1]["parts"] == 5
    )
    csv = db.export_csv(first)
    assert csv.splitlines()[0].startswith("part,time,model") and len(csv.splitlines()) == 6
    db.close()
    assert Database(tmp_path / "qc.sqlite").part(1)["model"] == "Plate"  # kept on disk


# ------------------------------------------------------------------ unsure
def _res(status: str, scores: dict[str, float]) -> InspectionResult:
    return InspectionResult(
        status,
        "p",
        "t",
        0.0,
        method_results=[MethodResult(k, v < 1, v) for k, v in scores.items()],
    )


def test_unsure_is_the_band_around_the_limit():
    levels = {"geometry": 1.0, "pca": 1.5}
    for status, scores, unsure in [
        ("OK", {"geometry": 0.5, "pca": 0.9}, False),  # pca 0.6 of its level
        ("OK", {"geometry": 0.85, "pca": 0.2}, True),
        ("OK", {"geometry": 0.3, "pca": 1.4}, True),  # 0.93 of the pca level
        ("NOK", {"geometry": 1.1, "pca": 0.2}, True),
        ("NOK", {"geometry": 2.0, "pca": 0.2}, False),
    ]:
        r = _res(status, scores)
        assess(r, levels, 0.8, 1.25)
        assert r.unsure is unsure, (status, scores)
    r = _res("OK", {"geometry": 0.9})
    assess(r, levels, 0.8, 1.25)
    assert r.reason.startswith("close to the limit") and r.margin == pytest.approx(0.9)
    r.rule_hit, r.status = True, "NOK"
    assess(r, levels, 0.8, 1.25)
    assert not r.unsure  # a defect marked by hand is a definite NOK


# ------------------------------------------------------------------ in operation
def _inspect_some(s, n=6):
    s.start()
    s.start_learning("Plate", auto_finish=True)
    s.teach.target = 4
    wait(lambda: s.mode == "idle" and s.model is not None, 120)
    s.start_inspection()
    wait(lambda: len(s.results.history) >= n, 120)
    s.stop_inspection()


def test_every_part_goes_into_the_database_and_the_overview(make_system):
    s = make_system(sim_defect_rate=0.5)
    _inspect_some(s)
    c = web_client(s)
    data = c.get("/api/parts?batch=current").json
    assert data["counts"]["total"] == len(s.results.history) >= 6
    p = data["parts"][0]
    assert p["model"] == "Plate" and p["status"] in ("OK", "NOK") and "margin" in p
    assert s.results.history[0]["part_id"] == p["id"]
    filters = c.get("/api/parts/filters").json
    assert filters["models"][0]["model"] == "Plate"
    nok = c.get("/api/parts?status=NOK").json["parts"]
    assert nok and all(q["status"] == "NOK" and not q["unsure"] for q in nok)
    assert c.get(f"/api/parts/{nok[0]['id']}/marked.img").status_code == 200
    assert c.get(f"/api/parts/{nok[0]['id']}").json["defects"]
    assert c.get("/api/parts?status=bogus").status_code == 400
    # measured values of every feature are stored for the detail view
    detail = c.get(f"/api/parts/{nok[0]['id']}").json
    geo = next(m for m in detail["methods"] if m["method"] == "geometry")["measurements"]
    holes = [m for m in geo if m["feature"].startswith("Hole ")]
    assert holes and all({"d_nominal", "d_tol", "pos_tol", "status"} <= h.keys() for h in holes)
    edge = next(m for m in detail["methods"] if m["method"] == "edge")["measurements"]
    assert (
        edge[0]["feature"] == "Outline edge"
        and {"contour", "contour_tol", "rough", "band"} <= edge[0].keys()
    )
    assert "mm_per_px" in detail
    assert c.get("/parts").status_code == 200 and b"Parts overview" in c.get("/parts").data
    # feedback reaches the database
    s.feedback(s.results.history[0]["image_id"], "nok")
    assert s.db.part(s.results.history[0]["part_id"])["feedback"] in ("missed", "confirmed_nok")


def test_finish_batch_keeps_the_parts_and_their_images(make_system, tmp_path):
    s = make_system(sim_defect_rate=0.6)
    _inspect_some(s)
    nok = s.db.parts(status="NOK")["parts"][0]
    info = s.archive_results("Monday")
    with zipfile.ZipFile(tmp_path / "archive" / info["file"]) as zf:
        assert "parts.csv" in zf.namelist()
        assert (
            zf.read("parts.csv").decode().count("\n")
            == s.db.parts(batch="all")["counts"]["total"] + 1
        )
    assert s.db.parts(batch="current")["counts"]["total"] == 0
    img = s.part_image(nok["id"], "marked")  # now read from the ZIP archive
    assert img is not None and img[0][:2] == b"\xff\xd8"


# ------------------------------------------------------------------ defects marked by hand
RNG = np.random.default_rng(11)


def _frame(dr=0.0, corner=2):
    p = S.make_part("E", None, RNG)
    if dr:
        p.corner_radii[corner] += dr
    pose = S.random_pose(RNG)
    return S.compose(p, pose, "front", rng=RNG), p, pose


def _corner_box(p, pose, corner, size=44):
    cx, cy, ang = pose
    v, a = p.outline[corner], math.radians(-ang)
    x, y = (
        cx + v[0] * math.cos(a) - v[1] * math.sin(a),
        cy + v[0] * math.sin(a) + v[1] * math.cos(a),
    )
    return (x - size / 2, y - size / 2, size, size)


@pytest.fixture(scope="module")
def milled() -> QCModel:
    return QCModel.train(
        "Milled", [_frame()[0] for _ in range(15)], LocalizationConfig(), MethodConfig()
    )


def test_marked_defect_is_learned_only_at_its_place(milled, tmp_path):
    def rate(dr, c):
        return np.mean([not milled.inspect(_frame(dr, c)[0], False).ok for _ in range(12)])

    assert rate(3.0, 2) <= 0.1  # a radius 3 px too large is not detected at first
    other_before = rate(3.0, 0)
    img, p, pose = _frame(3.0, 2)
    rule = milled.learn_defect(img, _corner_box(p, pose, 2), "Radius too large")
    assert rule["factor"] > 1 and not rule["detected_before"]
    assert rate(3.0, 2) >= 0.9  # now detected …
    assert rate(3.0, 0) == other_before  # … only at that corner
    assert all(milled.inspect(_frame()[0], False).ok for _ in range(20))  # good parts stay OK
    res = next(r for r in (milled.inspect(_frame(3.0, 2)[0], False) for _ in range(5)) if not r.ok)
    assert res.rule_hit and any(d.label == "Radius too large" for d in res.defects)
    milled.save(tmp_path)
    assert QCModel.load(tmp_path / "Milled").rules[0]["label"] == "Radius too large"
    with pytest.raises(ValueError, match="name"):
        milled.learn_defect(img, _corner_box(p, pose, 2), "  ")


def test_marking_a_defect_in_the_overview(make_system):
    s = make_system(sim_defect_rate=0.0)
    _inspect_some(s, 3)
    c = web_client(s)
    part = c.get("/api/parts").json["parts"][0]
    box = {"box": [200, 150, 60, 40], "label": "Edge too long"}
    assert c.post(f"/api/parts/{part['id']}/mark", json=box).status_code == 403  # setup PIN needed
    h = {
        "X-Setup-Token": c.post("/api/setup/unlock", json={"pin": s.cfg.ui.setup_pin}).json[
            "token"
        ]
    }
    r = c.post(f"/api/parts/{part['id']}/mark", json=box, headers=h).json
    assert r["ok"] and r["rule"]["label"] == "Edge too long" and r["rule"]["example"]
    assert s.model.rules and s.model.rules[0]["label"] == "Edge too long"
    assert any(m["rules"] for m in s.models.list())
    assert (
        c.post(
            f"/api/parts/{part['id']}/mark", json={"box": [1, 2], "label": "x"}, headers=h
        ).status_code
        == 400
    )
    assert c.delete("/api/models/Plate/rules/0", headers=h).json["ok"] and not s.model.rules
    assert c.delete("/api/models/Plate/rules/0", headers=h).status_code == 400


# ------------------------------------------------------------------ charts
def test_stats_and_charts(tmp_path):
    from qc import charts

    db = Database(tmp_path / "qc.sqlite")
    hole = [{"label": "Hole missing"}]
    for i, (m, s, u, d) in enumerate(
        [
            ("Plate", "OK", 0, []),
            ("Plate", "NOK", 0, hole),
            ("Plate", "NOK", 0, [*hole, {"label": "Scratch"}]),
            ("Plate", "OK", 1, []),
            ("Bracket", "NOK", 0, [{"label": "Scratch"}, {"label": "Scratch"}]),
            ("Bracket", "NO_PART", 0, []),
        ]
    ):
        db.add_part({"time": f"t{i}", "model": m, "status": s, "unsure": u, "defects": d})
    st = db.stats()
    plate = next(r for r in st["by_model"] if r["model"] == "Plate")
    assert (plate["ok"], plate["nok"], plate["unsure"], plate["total"]) == (1, 2, 1, 4)
    # a part counts once per defect type
    assert st["defects"] == [
        {"label": "Hole missing", "parts": 2},
        {"label": "Scratch", "parts": 2},
    ] or st["defects"] == [{"label": "Scratch", "parts": 2}, {"label": "Hole missing", "parts": 2}]
    assert db.stats(model="Bracket")["defects"] == [{"label": "Scratch", "parts": 1}]
    for name in charts.CHARTS:
        svg = charts.render(name, st)
        assert svg.startswith("<svg") and svg.endswith("</svg>") and "qcc-" in svg
    assert "Plate" in charts.render("results", st) and "50.0 % NOK" in charts.render("results", st)
    empty = db.stats(model="nothing")
    assert "No inspected parts yet" in charts.render("results", empty)
    assert "No defects found" in charts.render("defects", empty)
    many = [{"label": f"defect {i}", "parts": 20 - i} for i in range(15)]
    assert "+ 3 more defect types" in charts.defects_chart(many)
    assert "&lt;b&gt;" in charts.defects_chart([{"label": "<b>", "parts": 1}])  # names are escaped


def test_charts_in_the_overview_and_the_batch_archive(make_system, tmp_path):
    s = make_system(sim_defect_rate=0.6)
    _inspect_some(s)
    c = web_client(s)
    st = c.get("/api/parts/stats?batch=current").json
    assert st["by_model"][0]["model"] == "Plate" and "timeline" not in st
    r = c.get("/api/parts/charts/defects.svg?model=Plate")
    assert r.status_code == 200 and r.mimetype == "image/svg+xml" and b"<svg" in r.data
    assert c.get("/api/parts/charts/nothing.svg").status_code == 404
    info = s.archive_results("Charts")
    with zipfile.ZipFile(tmp_path / "archive" / info["file"]) as zf:
        names = zf.namelist()
        assert {"charts/results.svg", "charts/defects.svg", "charts/stats.json"} <= set(names)
        assert "charts/timeline.svg" not in names
        assert b"Plate" in zf.read("charts/results.svg")
