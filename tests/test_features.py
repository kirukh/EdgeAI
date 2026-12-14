"""Tests of the features around the core pipeline.

Decision rule, sensitivity, sub-pixel measurement, drift, mm dimensions, multi-shot voting,
supervisor feedback, camera setup, web security, config.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import ClassVar

import cv2
import numpy as np
import pytest
from conftest import shots, wait, web_client

from qc import synthetic as S
from qc.alignment import detect_part, levels, render, to_gray
from qc.config import AppConfig, ConfigError, DriftConfig, LocalizationConfig, MethodConfig
from qc.drift import DriftMonitor
from qc.inspection import vote
from qc.methods import MethodResult, find_holes
from qc.model import InspectionResult, QCModel, decide


# ------------------------------------------------------------------ decision
def test_fusion_rule():
    cfg = MethodConfig(decision="fusion", pca_standalone=1.5)

    def r(m, s):
        return MethodResult(m, s < 1, s)

    # ML alone, weak → OK
    assert decide([r("geometry", 0.2), r("diff", 0.3), r("pca", 1.2)], cfg)[0] is True
    # ML alone, strong → NOK
    assert decide([r("geometry", 0.2), r("diff", 0.3), r("pca", 1.6)], cfg)[0] is False
    # two agree → NOK
    assert decide([r("geometry", 0.2), r("diff", 1.05), r("pca", 1.2)], cfg)[0] is False
    # geometry decides alone
    assert decide([r("geometry", 1.01), r("diff", 0.0), r("pca", 0.0)], cfg)[0] is False
    assert (
        decide([r("geometry", 0.2), r("diff", 0.3), r("pca", 1.2)], replace(cfg, decision="or"))[0]
        is False
    )


def test_sensitivity_changes_tolerance():
    rng = np.random.default_rng(1)
    model = QCModel.train(
        "A", shots("A", "front", 10, rng), LocalizationConfig(), MethodConfig(methods=["geometry"])
    )
    part = S.make_part("A", None, rng)
    part.holes[0]["x"] += 4.5  # 4.5 px offset – inside the default tolerance of 6 px
    img = S.compose(part, S.random_pose(rng), "front", rng=rng)
    assert model.inspect(img, False).ok
    strict = model.inspect(img, False, sensitivity={"geometry": 2.0})  # tolerance 3 px
    assert strict.status == "NOK" and strict.defects[0].kind == "HOLE_POSITION"
    model.set_sensitivity({"geometry": 2.0})  # stored in the model → used by default
    assert model.inspect(img, False).status == "NOK"


def test_subpixel_hole_measurement():
    """Known sub-pixel shifts must be measured with < 0.06 px error (binary masks: ~0.2 px)."""
    cfg = LocalizationConfig()
    part = S.make_part("A", None, np.random.default_rng(0))
    xs = []
    for dx in np.arange(0, 1.01, 0.1):
        f = S.compose(part, (320 + dx, 240, 0), "back", rng=np.random.default_rng(1))
        g = to_gray(f)
        det = detect_part(g, cfg)
        a = render(
            f,
            g,
            det,
            np.array([[1, 0, -120], [0, 1, -100], [0, 0, 1]], float),
            (400, 280),
            *levels(g, det),
        )
        xs.append(min(find_holes(a, 40)[0], key=lambda h: h.cx).cx)
    err = (np.array(xs) - xs[0]) - np.arange(0, 1.01, 0.1)
    assert np.sqrt(np.mean(err**2)) < 0.06


def test_drift_detects_darker_lighting():
    rng = np.random.default_rng(9)
    model = QCModel.train(
        "A", shots("A", "front", 10, rng), LocalizationConfig(), MethodConfig(methods=["geometry"])
    )
    mon = DriftMonitor(DriftConfig(window=10))
    mon.reset(model.baseline)
    for f in shots("A", "front", 10, rng):
        mon.update(model.inspect(f, False).measurements)
    assert not mon.state()["warnings"]
    for f in shots("A", "front", 10, rng):
        dark = (f.astype(np.float32) * 0.7).astype(np.uint8)  # LEDs lost 30 % brightness
        mon.update(model.inspect(dark, False).measurements)
    assert any("Contrast" in w for w in mon.state()["warnings"])


def test_dimensions_in_mm():
    rng = np.random.default_rng(3)
    mm = 0.25
    model = QCModel.train(
        "A",
        shots("A", "front", 8, rng),
        LocalizationConfig(),
        replace(MethodConfig(methods=["geometry"]), pos_tol_mm=0.5),
        mm_per_px=mm,
    )
    assert model.report["methods"]["geometry"]["hole_diameters_mm"][0] == pytest.approx(
        34.9 * mm, abs=0.4
    )
    r = model.inspect(shots("A", "front", 1, rng, "position")[0], False)
    d = next(x for x in r.defects if x.kind == "HOLE_POSITION")
    assert "mm" in d.detail and "tolerance 0.50 mm" in d.detail


@pytest.mark.parametrize("mode", ["flip", "off"])
def test_rotation_modes(mode):
    rng = np.random.default_rng(10)
    loc = replace(LocalizationConfig(), rotation_search=mode)
    kw = {"allow_flip": mode == "flip"}
    model = QCModel.train("A", shots("A", "front", 10, rng, **kw), loc, MethodConfig())
    assert all(model.inspect(f, False).ok for f in shots("A", "front", 8, rng, **kw))
    assert all(
        model.inspect(f, False).status == "NOK"
        for f in shots("A", "front", 3, rng, "missing", **kw)
    )


# ------------------------------------------------------------------ majority vote
def _res(status, worst=0.0):
    return InspectionResult(status, "m", "t", 10.0, worst=worst)


def test_vote():
    assert vote([_res("OK"), _res("NOK", 2), _res("OK")]).status == "OK"
    nok = vote([_res("NOK", 1.2), _res("NOK", 3.0), _res("OK")])
    assert nok.status == "NOK" and nok.worst == 3.0  # the clearest NOK shot is shown
    assert nok.shots == ["NOK", "NOK", "OK"] and nok.time_ms == 30.0
    assert vote([_res("NO_PART"), _res("OK"), _res("NOK")]).status == "NOK"  # tie → safe side
    assert vote([_res("NO_PART"), _res("OK"), _res("NOK")], tie_is_nok=False).status == "OK"
    assert vote([_res("NO_PART"), _res("NO_PART")]).status == "NO_PART"


# ------------------------------------------------------------------ system
def test_multishot_voting(make_system):
    s = make_system(sim_defect_rate=0.5)
    s.start()
    s.start_learning("Plate")
    wait(lambda: s.teach.count >= 7)
    s.finish_learning()
    wait(lambda: s.mode == "idle" and s.model is not None)
    assert s.shots_per_part == 3  # always on, no setting needed
    s.cfg.inspection.shots_per_part = 1
    assert s.shots_per_part == 3  # cannot be switched off
    s.cfg.inspection.confirm_margin = 0.0  # evaluate every image in this test
    s.start_inspection()
    wait(lambda: len(s.results.history) >= 6)
    s.stop_inspection()
    hist = list(s.results.history)
    assert any(len(h["shots"]) == 3 for h in hist)
    agree = np.mean([(h["status"] == "OK") == (h["ground_truth"] == "ok") for h in hist])
    assert agree >= 0.8


def test_supervisor_feedback_flow(make_system):
    s = make_system(sim_defect_rate=1.0)
    s.start()
    s.start_learning("Plate")
    wait(lambda: s.teach.count >= 6)
    s.finish_learning()
    wait(lambda: s.mode == "idle" and s.model is not None)
    s.start_inspection()
    wait(lambda: any(h["status"] == "NOK" for h in s.results.history))
    s.stop_inspection()
    rid = next(h["image_id"] for h in s.results.history if h["status"] == "NOK")
    from qc.learning import KNOWN_BAD, PENDING, LearningStore

    store = LearningStore(s.model.path)
    out = s.feedback(rid, "ok")  # "within our tolerance" → waits for the next model update
    assert out["outcome"] == "false_alarm" and out["waiting"] == 1 and store.count(PENDING) == 1
    assert s.results.feedback_counts["false_alarm"] == 1
    s.feedback(rid, "nok")  # supervisor changes their mind – the last word counts
    assert s.results.feedback_counts == {"false_alarm": 0, "missed": 0, "confirmed": 1}
    assert store.count(PENDING) == 0 and store.count(KNOWN_BAD) == 1  # now a test part instead
    from qc import archive as qa

    summary = qa.summarize(s.cfg.storage.results_dir)["supervisor_feedback"]
    assert summary["reviewed"] == 1 and summary["confirmed"] == 1
    with pytest.raises(ValueError):
        s.feedback(rid, "maybe")


def test_teach_in_finishes_by_itself(make_system):
    s = make_system(sim_defect_rate=0.2)
    s.cfg.target_reference_count = 6
    s.teach.target = 6
    s.start()
    s.start_learning("Plate", auto_finish=True)
    wait(lambda: s.mode == "idle" and s.model is not None, 120)  # no "finish" click needed
    assert s.model.n_samples == 6 and s.model.path is not None
    st = s.status()
    assert isinstance(st["notices"], list) and st["learning"]["minimum"] >= 1


def test_overloaded_worker_logs_uninspected_parts(make_system):
    """Queue full (Pi cannot keep up): the part is logged as not inspected and reported."""
    s = make_system()
    s.mode = "inspecting"
    frame = np.zeros((48, 64, 3), np.uint8)
    for _ in range(3):  # worker not started → the queue fills up
        s._submit([frame], False)
    assert s.results.skipped == 0
    s._submit([frame], False)
    assert s.results.skipped == 1
    assert any("could not be inspected" in n["text"] for n in s.supervisor_notices())
    log = next((s.results.day_dir()).glob("inspection_log.csv")).read_text(encoding="utf-8")
    assert "NOT_INSPECTED" in log


def test_focus_assistant_measures_sharpness(make_system):
    """Sharp image → higher value than a blurred one; the overlay runs inside the preview."""
    from qc.camera_setup import CameraSetup

    rng = np.random.default_rng(31)
    sharp = cv2.cvtColor(shots("A", "front", 1, rng)[0], cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2.5)
    assert CameraSetup.sharpness(sharp) > 2 * CameraSetup.sharpness(blurred)
    s = make_system()
    s.set_focus_assist(True)
    frame = s._read()
    s.trigger.update(frame)
    s._update_preview(frame)
    st = s.status()
    assert (
        st["focus_assist"]["value"] > 0
        and st["focus_assist"]["best"] >= st["focus_assist"]["value"]
    )
    s.set_focus_assist(False)
    assert s.status()["focus_assist"] is None


def test_focus_assistant_ends_with_the_setup_area(make_system):
    """Leaving the setup area (lock) or its timeout switches the focus assistant off.

    The operator screen has no button for it, so its overlay must not stay in the live image.
    """
    s = make_system()
    c = web_client(s)
    tok = c.post("/api/setup/unlock", json={"pin": s.cfg.ui.setup_pin}).json["token"]
    h = {"X-Setup-Token": tok}
    assert c.post("/api/focus", json={"on": True}, headers=h).json["ok"]
    assert c.get("/api/status").json["focus_assist"] is not None  # setup open → stays on
    c.post("/api/setup/lock", headers=h)
    assert s.cam.focus is None and c.get("/api/status").json["focus_assist"] is None
    tok = c.post("/api/setup/unlock", json={"pin": s.cfg.ui.setup_pin}).json["token"]
    assert c.post("/api/focus", json={"on": True}, headers={"X-Setup-Token": tok}).json["ok"]
    s.cfg.ui.setup_timeout_min = 0  # the setup session times out
    time.sleep(0.01)
    assert c.get("/api/status").json["focus_assist"] is None
    # logged once per switch-off
    assert sum("Focus assistant off" in m["text"] for m in s.messages) == 2


# ------------------------------------------------------------ automatic camera setup
def test_autosetup_building_blocks():
    from qc import autosetup as AS
    from qc.config import AutoSetupConfig

    ac = AutoSetupConfig()
    e, g, done = AS.next_exposure(4000, 1.0, 255, ac)  # clipped → halve
    assert e == 2000 and g == 1.0 and not done
    e, g, done = AS.next_exposure(4000, 1.0, 112.5, ac)  # too dark → exposure ×2
    assert e == 8000 and not done
    e, g = AS.split_exposure(16000, 4000, ac)  # above the limit → gain
    assert e == 4000 and g == 4.0
    mains = AutoSetupConfig(flicker_free_hz=50, max_exposure_us=20000, min_gain=0.25)
    assert AS.split_exposure(6000, 20000, mains) == (10000, 0.6)  # one flicker period, less gain
    assert AS.split_exposure(17000, 20000, mains) == (20000, 0.85)
    assert AS.split_exposure(60000, 20000, mains) == (20000, 3.0)  # limit reached → more gain
    # limit below one period → as before
    assert AS.split_exposure(3000, 5000, mains) == (3000, 1.0)
    crop, zoom = AS.crop_for_path((0.5, 0.5), (0.2, 0.267), "x", ac)
    assert abs(crop[2] - crop[3]) < 1e-9 and 1.0 < zoom <= ac.max_zoom  # square pixels, zoomed in
    assert crop[0] >= 0 and crop[0] + crop[2] <= 1 and crop[1] + crop[3] <= 1
    # clamped to sensor and max zoom
    crop, zoom = AS.crop_for_path((0.9, 0.1), (0.05, 0.067), "y", ac)
    assert zoom == ac.max_zoom and crop[0] + crop[2] <= 1.0 + 1e-9 and crop[1] >= 0
    track = [(i * 0.1, 0.1 + i * 0.05, 0.5 + 0.001 * i) for i in range(10)]
    path = AS.path_from_track(track)
    assert (
        path["axis"] == "x"
        and abs(path["across"] - 0.5) < 0.01
        and abs(path["speed"] - 0.5) < 0.05
    )
    # did not move
    assert AS.path_from_track([(0, 0.5, 0.5), (1, 0.5, 0.5), (2, 0.51, 0.5)]) is None


def test_edge_width_detects_blur():
    from qc import autosetup as AS

    rng = np.random.default_rng(41)
    gray = cv2.cvtColor(shots("A", "front", 1, rng)[0], cv2.COLOR_BGR2GRAY)
    det = detect_part(gray, LocalizationConfig())
    sharp = AS.edge_width(gray, det.contour)
    blurry = AS.edge_width(cv2.GaussianBlur(gray, (0, 0), 2.5), det.contour)
    assert sharp < 3.0 < blurry, (sharp, blurry)


def test_automatic_camera_setup_end_to_end(make_system):
    """Badly over-exposed camera + small parts.

    The setup fixes exposure, measures belt direction and speed, zooms in, the profile is stored
    with the model and re-applied when it is selected.
    """
    s = make_system(
        sim_defect_rate=0.0, exposure_us=9000, sim_part_scale=0.5, fps=60, sim_speed_px=12
    )
    s.cfg.target_reference_count = 6
    s.teach.target = 6
    s.start()
    s.start_camera_setup()
    wait(lambda: s.mode == "idle", 60)
    assert s.cam.status["error"] is None, s.cam.status
    prof = s.cam.pending_profile
    assert prof["exposure_us"] < 9000 and prof["crop"] == [0.0, 0.0, 1.0, 1.0]
    s.start_learning("Small plate", auto_finish=True)
    wait(lambda: s.cam.path is None, 60)  # first part: belt direction + zoom
    assert s.cam.profile["axis"] == "x" and s.cam.profile["zoom"] > 1.3
    assert s.cam.profile["motion_blur_px"] <= s.cfg.autosetup.max_blur_px + 1e-6
    wait(lambda: s.mode == "idle" and s.model is not None, 180)
    cp = s.model.camera_profile
    assert cp["auto"] and cp["zoom"] > 1.3 and cp["sharp"]
    assert abs(s.camera.crop[2] - 1 / cp["zoom"]) < 0.01
    s.cam.apply(None)  # no model → base settings; selecting the part again restores its profile
    assert s.camera.crop == (0.0, 0.0, 1.0, 1.0)
    s.select_model(s.model.slug)
    assert abs(s.camera.crop[2] - 1 / cp["zoom"]) < 0.01
    s.start_inspection()
    wait(lambda: len(s.results.history) >= 4, 120)
    s.stop_inspection()
    assert all(h["status"] == "OK" for h in s.results.history), [
        h["defects"] for h in s.results.history
    ]


def test_automatic_focus_on_cameras_with_focus_motor(make_system):
    s = make_system(sim_autofocus=True, sim_defocus=2.5, fps=60)
    s.start()
    s.start_camera_setup()
    wait(lambda: s.mode == "idle", 60)
    r = s.cam.status["result"]
    assert r["autofocus"] and r["lens_position"] == 4.0 and s.camera.defocus == 0
    assert r["edge_width_px"] < 3.0


# ------------------------------------------------------------------ web security
def test_setup_pin_protects_expert_functions(make_system):
    s = make_system()
    s.cfg.ui.setup_pin = "4711"
    c = web_client(s)
    assert c.post("/api/counters/reset").status_code == 403  # setup function
    assert c.post("/api/focus", json={"on": True}).status_code == 403
    assert c.post("/api/setup/unlock", json={"pin": "0000"}).status_code == 403
    tok = c.post("/api/setup/unlock", json={"pin": "4711"}).json["token"]
    h = {"X-Setup-Token": tok}
    assert c.get("/api/setup/check", headers=h).json["unlocked"]
    assert c.post("/api/focus", json={"on": True}, headers=h).json["ok"]
    assert s.cam.focus is not None
    c.post("/api/setup/lock", headers=h)
    assert c.post("/api/focus", json={"on": False}, headers=h).status_code == 403
    s.cfg.ui.setup_pin = ""  # no PIN configured → open
    assert c.post("/api/counters/reset").json["ok"]


def test_pin_lockout_is_per_device(make_system):
    """5 wrong PINs block only the device that typed them (no lock-out of the technician)."""
    s = make_system()
    s.cfg.ui.setup_pin = "4711"
    c = web_client(s)
    attacker = {"REMOTE_ADDR": "10.0.0.66"}
    for _ in range(5):
        c.post("/api/setup/unlock", json={"pin": "1"}, environ_base=attacker)
    assert (
        c.post("/api/setup/unlock", json={"pin": "4711"}, environ_base=attacker).status_code == 429
    )
    assert c.post(
        "/api/setup/unlock", json={"pin": "4711"}, environ_base={"REMOTE_ADDR": "10.0.0.5"}
    ).json["ok"]


def test_csrf_and_security_headers(make_system):
    from qc.web import create_app

    s = make_system()
    bare = create_app(s).test_client()  # like a form on a foreign web page: no custom header
    r = bare.post("/api/inspect/stop")
    assert r.status_code == 403 and "X-QC-Client" in r.json["error"]
    assert bare.get("/api/status").status_code == 200  # reading needs no header
    resp = web_client(s).get("/")
    assert (
        resp.headers["X-Frame-Options"] == "DENY"
        and "default-src 'self'" in resp.headers["Content-Security-Policy"]
    )
    assert web_client(s).get("/api/status").headers["Cache-Control"] == "no-store"


# ------------------------------------------------------------------ config + compatibility
def test_config_validation_reports_typos_and_bad_values():
    AppConfig.load("config.example.json")  # shipped file is valid
    with pytest.raises(ConfigError, match="exposure"):
        AppConfig.from_dict({"camera": {"exposure": 3000}})  # typo of exposure_us
    with pytest.raises(ConfigError, match=r"trigger\.axis"):
        AppConfig.from_dict({"trigger": {"axis": "z"}})
    with pytest.raises(ConfigError, match="power_line_hz"):
        AppConfig.from_dict({"camera": {"power_line_hz": 55}})
    with pytest.raises(ConfigError, match="shots_per_part"):
        AppConfig.from_dict({"inspection": {"shots_per_part": 1}})


def test_config_of_the_full_version_still_loads(make_system):
    """config.json from the full version: removed sections are ignored and reported, not fatal."""
    cfg = AppConfig.from_dict(
        {
            "self_learning": {"max_references": 40},
            "io": {"enabled": False},
            "ui": {"preview_fps": 5},
        }
    )
    assert cfg.ignored == ["io", "self_learning"] and cfg.ui.preview_fps == 5
    assert "ignored" not in cfg.to_dict()


def test_model_of_the_full_version_still_loads(tmp_path):
    """Single-light model saved by the full version (recipe.json + channels/main).

    Loads, and the first change converts the folder to the current layout.
    """
    rng = np.random.default_rng(6)
    m = QCModel.train(
        "Old",
        shots("A", "front", 6, rng),
        LocalizationConfig(),
        MethodConfig(methods=["geometry"]),
    )
    m.save(tmp_path / "x")
    old = tmp_path / "models" / "Old"
    (old / "channels").mkdir(parents=True)
    (tmp_path / "x" / "Old").rename(old / "channels" / "main")
    (old / "recipe.json").write_text(
        json.dumps(
            {
                "name": "Old",
                "channels": ["main"],
                "format": 3,
                "sensitivity": {"geometry": 1.3},
                "camera_profile": {"zoom": 2.0},
            }
        )
    )
    loaded = QCModel.load(old)
    assert loaded.sensitivity["geometry"] == 1.3 and loaded.camera_profile == {"zoom": 2.0}
    assert len(loaded.reference_frames()) == 6
    loaded.set_sensitivity({"diff": 0.8})
    assert (old / "meta.json").exists() and not (old / "recipe.json").exists()
    again = QCModel.load(old)
    assert (
        again.sensitivity == {"geometry": 1.3, "edge": 1.0, "diff": 0.8, "pca": 1.0}
        and len(again.reference_frames()) == 6
    )
    img = shots("A", "front", 1, rng, "missing")[0]
    assert again.inspect(img, False).status == "NOK"


# ------------------------------------------------------------------ camera sources
class FakeRequest:
    """Stand-ins for picamera2 – the Pi camera code is normally only runnable on a Pi."""

    def make_array(self, name):
        return np.zeros((480, 640, 3), np.uint8)

    def get_metadata(self):
        return {"SensorTimestamp": time.monotonic_ns() - 20_000_000, "ColourGains": (1.5, 1.7)}

    def release(self):
        pass


class FakePicamera2:
    camera_controls: ClassVar[dict] = {
        "ScalerCrop": ((0, 0, 64, 64), (0, 0, 3280, 2464), (0, 0, 3280, 2464)),
        "ExposureTime": (1, 1, 1),
    }
    camera_properties: ClassVar[dict] = {"Model": "imx219", "PixelArraySize": (3280, 2464)}

    def __init__(self):
        self.controls, self.video_kwargs = {}, None

    def create_video_configuration(self, **kw):
        self.video_kwargs = kw
        return kw

    def configure(self, c):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass

    def set_controls(self, d):
        self.controls.update(d)

    def capture_request(self):
        return FakeRequest()

    def capture_metadata(self):
        return {
            "ScalerCrop": (0, 0, 3280, 2464),
            "LensPosition": self.controls.get("LensPosition", 2.0),
        }

    def autofocus_cycle(self):
        self.controls["AfCycle"] = True

    def camera_configuration(self):
        return {"sensor": {"output_size": (1640, 1232)}}


class FakeAutofocusPicamera2(FakePicamera2):
    """Camera Module 3: with focus motor."""

    camera_controls: ClassVar[dict] = {**FakePicamera2.camera_controls, "AfMode": (0, 2, 0)}


def test_pi_camera_source_against_fake_picamera2(monkeypatch):
    """The Pi camera code (normally only runnable on a Pi) against a stand-in for picamera2."""
    import sys
    import types

    monkeypatch.setitem(sys.modules, "picamera2", types.SimpleNamespace(Picamera2=FakePicamera2))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    from qc.camera import PiCameraSource
    from qc.config import CameraConfig

    cfg = CameraConfig(
        source="pi", width=640, height=480, sensor_mode=[1640, 1232], exposure_us=2000
    )
    cam = PiCameraSource(cfg)
    assert (
        cam.cam.video_kwargs["sensor"] == {"output_size": (1640, 1232)}
        and cam.cam.video_kwargs["queue"] is False
    )
    assert not cam.has_autofocus and "fixed-focus" in cam.info and "readout 1640×1232" in cam.info
    assert cam.cam.controls["AeEnable"] is False and cam.cam.controls["ExposureTime"] == 2000
    frame = cam.read()
    # age from the sensor timestamp
    assert frame.shape == (480, 640, 3) and 0.01 < cam.last_age_s < 0.5
    assert cam.awb_result() == (1.5, 1.7)
    cam.set_crop((0.25, 0.25, 0.5, 0.5))
    assert cam.cam.controls["ScalerCrop"] == (820, 616, 1640, 1232) and cam.crop == (
        0.25,
        0.25,
        0.5,
        0.5,
    )
    cam.set_exposure(800, 2.0)
    assert cam.cam.controls["ExposureTime"] == 800 and cam.cam.controls["AnalogueGain"] == 2.0


def test_pi_camera_with_focus_motor(monkeypatch):
    """Camera Module 3.

    One autofocus run at start (or a fixed lens position), autofocus on the part.
    """
    import sys
    import types

    monkeypatch.setitem(
        sys.modules, "picamera2", types.SimpleNamespace(Picamera2=FakeAutofocusPicamera2)
    )
    monkeypatch.setattr(time, "sleep", lambda s: None)
    from qc.camera import PiCameraSource
    from qc.config import CameraConfig

    cam = PiCameraSource(CameraConfig(source="pi", exposure_us=0))
    assert (
        cam.has_autofocus
        and cam.cam.controls["AfCycle"]
        and "focus fixed at 2.00 dioptres (≈ 50 cm)" in cam.info
    )
    assert "AeEnable" not in cam.cam.controls  # exposure_us = 0 → automatic exposure
    cam = PiCameraSource(CameraConfig(source="pi", lens_position=4.0))
    assert cam.cam.controls["AfMode"] == 0 and "4.00 dioptres" in cam.info  # fixed lens position
    cam.set_lens(5.0)
    assert cam.cam.controls["LensPosition"] == 5.0
    cam.set_colour_gains((1.2, 1.4))
    assert cam.cam.controls["ColourGains"] == (1.2, 1.4) and cam.cam.controls["AwbEnable"] is False
    cam.awb_start()
    assert cam.cam.controls["AwbEnable"] is True
    cam.set_crop((0.5, 0.5, 0.5, 0.5))
    cam.af_start((0.0, 0.0, 0.5, 0.5))  # window on a quarter of the zoomed image
    assert (
        cam.cam.controls["AfWindows"] == [(1640, 1232, 820, 616)]
        and cam.cam.controls["AfTrigger"] == 0
    )
    assert cam.af_state() == ("scanning", None)
    cam.last_metadata = {"AfState": 2, "LensPosition": 3.5}
    assert cam.af_state() == ("focused", 3.5)
    cam.last_metadata = {"AfState": 3}
    assert cam.af_state() == ("failed", None)
    cam.close()


def test_camera_sources_from_the_config(tmp_path):
    from qc.camera import FolderSource, SimulatorSource, open_camera
    from qc.config import CameraConfig

    assert isinstance(open_camera(CameraConfig(source="sim")), SimulatorSource)
    with pytest.raises(RuntimeError, match="No images"):
        open_camera(CameraConfig(source=f"folder:{tmp_path}"))
    for i in range(2):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((48, 64, 3), i, np.uint8))
    src = open_camera(CameraConfig(source=f"folder:{tmp_path}"))
    assert (
        isinstance(src, FolderSource) and not src.continuous and src.current_file.name == "0.png"
    )
    assert (
        src.next_part()[0, 0, 0] == 0
        and src.next_part()[0, 0, 0] == 1
        and src.current_file.name == "1.png"
    )
    assert src.next_part()[0, 0, 0] == 0  # loops by default
    assert FolderSource(str(tmp_path), loop=False).next_part() is not None
    with pytest.raises(ValueError, match="Unknown camera source"):
        open_camera(CameraConfig(source="ftp:camera"))
    with pytest.raises(RuntimeError, match="Could not open camera"):
        open_camera(CameraConfig(source="usb:/dev/does-not-exist"))


# ------------------------------------------------------------ stop-and-go belt ("still" capture
# mode)
def _drive(trig, xs, rng):
    part = S.make_part("A", None, np.random.default_rng(0))
    return [
        i for i, x in enumerate(xs) if trig.update(S.compose(part, (x, 240, 2), "front", rng=rng))
    ]


def test_still_mode_captures_only_the_resting_part():
    from qc.config import TriggerConfig
    from qc.trigger import PartTrigger

    rng = np.random.default_rng(3)
    brake = [320 - 60 * t**2 for t in np.linspace(1, 0, 8)]  # brakes into the centre
    xs = [*range(-150, 260, 14), *brake, *[320] * 10, *range(334, 900, 14)]
    rest = xs.index(320)  # first frame at rest
    passing = _drive(PartTrigger(TriggerConfig(), LocalizationConfig()), xs, rng)
    assert len(passing) == 1 and passing[0] <= rest  # "pass": already while braking
    trig = PartTrigger(TriggerConfig(mode="still"), LocalizationConfig())
    still = _drive(trig, xs, rng)
    assert (
        len(still) == 1
        and still[0] > passing[0]
        and xs[still[0]] == 320
        and trig.moving_captures == 0
    )
    # abrupt stop (like a stop-and-go video)
    jump = [*range(-150, 300, 45), *[320] * 10, *range(365, 900, 45)]
    trig = PartTrigger(TriggerConfig(mode="still"), LocalizationConfig())
    assert _drive(trig, jump, rng) == [jump.index(320) + 2]  # after three frames at rest
    trig = PartTrigger(TriggerConfig(mode="still"), LocalizationConfig())  # belt does not stop
    moving = _drive(trig, list(range(-150, 900, 14)), rng)
    assert len(moving) == 1 and trig.moving_captures == 1  # still captured, but counted


def test_still_mode_with_a_stop_and_go_belt(make_system):
    s = make_system(sim_defect_rate=0.0, sim_stop_frames=12)
    s.cfg.trigger.mode = "still"
    s.start()
    s.start_learning("Plate", auto_finish=True)
    s.teach.target = 4
    wait(lambda: s.mode == "idle" and s.model is not None, 120)
    s.start_inspection()
    wait(lambda: len(s.results.history) >= 3, 120)
    s.stop_inspection()
    assert s.trigger.moving_captures == 0 and all(h["status"] == "OK" for h in s.results.history)
    # resting part: one averaged image, no vote
    assert all(h["shots"] == ["OK"] for h in s.results.history)
    assert not any("did not stop" in n["text"] for n in s.supervisor_notices())
    s.camera.cfg.sim_stop_frames = (
        0  # the belt no longer stops: parts are captured in motion and reported
    )
    s.start_inspection()
    wait(lambda: s.trigger.moving_captures >= 1, 60)
    s.stop_inspection()
    assert any("did not stop" in n["text"] for n in s.supervisor_notices())
    s.reset_counts()
    assert s.trigger.moving_captures == 0


def test_manual_check_mode_captures_only_on_request(make_system):
    """No belt: a part is laid under the camera and checked with the capture button."""
    s = make_system(sim_defect_rate=0.0)
    s.set_trigger_mode("manual")
    s.start()

    def lay_part_and_capture() -> None:
        s.camera.hold_part(True)  # a new good part lies still under the camera
        s._wait_frames(3)
        s.manual_capture()

    s.start_learning("Plate", auto_finish=True)
    s.teach.target = 4
    s._wait_frames(40)
    assert s.teach.count == 0  # nothing is captured automatically
    while s.mode == "learning":
        n = s.teach.count
        try:
            lay_part_and_capture()
        except ValueError:  # the teach-in finished by itself after the last part
            break
        wait(lambda n=n: s.teach.count > n or s.mode != "learning", 60)
    wait(lambda: s.mode == "idle" and s.model is not None, 120)
    s.start_inspection()
    s._wait_frames(40)
    assert not s.results.history
    lay_part_and_capture()
    wait(lambda: len(s.results.history) == 1, 60)
    s._wait_frames(20)
    assert [h["status"] for h in s.results.history] == ["OK"]  # one capture → one result
    assert s.results.history[0]["shots"] == ["OK"]  # the resting part: 3 images averaged into one
    s.stop_inspection()
    with pytest.raises(ValueError):
        s.set_trigger_mode("sometimes")


def test_shots_of_a_resting_part_are_averaged():
    from qc.inspection import merge_still

    rng = np.random.default_rng(0)
    clean = np.full((60, 80, 3), 120, np.float32)
    shots = [
        np.clip(clean + rng.normal(0, 6, clean.shape), 0, 255).astype(np.uint8) for _ in range(3)
    ]
    still = [(0.5, 0.4), (0.501, 0.4), (0.5, 0.401)]
    merged = merge_still(shots, still, 0.004)
    assert len(merged) == 1 and merged[0].dtype == np.uint8
    noise = [float(np.std(s.astype(np.float32) - clean)) for s in (shots[0], merged[0])]
    assert noise[1] < 0.65 * noise[0]  # ≈ 1/√3
    # part moved → vote
    assert merge_still(shots, [(0.5, 0.4), (0.52, 0.4), (0.54, 0.4)], 0.004) is shots
    assert merge_still(shots[:1], still[:1], 0.004) == shots[:1]


def test_capture_mode_switch_via_setup_api(make_system, tmp_path):
    s = make_system()
    s.cfg.path = str(tmp_path / "config.json")
    c = web_client(s)
    assert c.post("/api/trigger-mode", json={"mode": "still"}).status_code == 403  # setup function
    tok = c.post("/api/setup/unlock", json={"pin": s.cfg.ui.setup_pin}).json["token"]
    h = {"X-Setup-Token": tok}
    assert c.post("/api/trigger-mode", json={"mode": "sometimes"}, headers=h).status_code == 400
    assert c.post("/api/trigger-mode", json={"mode": "manual"}, headers=h).json["ok"]
    assert c.get("/api/status").json["trigger_mode"] == "manual"
    assert c.post("/api/trigger-mode", json={"mode": "still"}, headers=h).json["ok"]
    assert c.get("/api/status").json["trigger_mode"] == "still"
    assert AppConfig.load(tmp_path / "config.json").trigger.mode == "still"


# ------------------------------------------------------------ USB camera (Logitech C310 on a
# Raspberry Pi 5)
C310_CTRLS = """
User Controls

                     brightness 0x00980900 (int)    : min=0 max=255 step=1 default=128 value=128
                       contrast 0x00980901 (int)    : min=0 max=255 step=1 default=32 value=32
                     saturation 0x00980902 (int)    : min=0 max=255 step=1 default=32 value=32
        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
                           gain 0x00980913 (int)    : min=0 max=255 step=1 default=64 value=64
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=2 (60 Hz)
      white_balance_temperature 0x0098091a (int)    : min=0 max=10000 step=10 default=4000 value=4000 flags=inactive
                      sharpness 0x0098091b (int)    : min=0 max=255 step=1 default=24 value=24
         backlight_compensation 0x0098091c (int)    : min=0 max=1 step=1 default=0 value=0

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
         exposure_time_absolute 0x009a0902 (int)    : min=1 max=10000 step=1 default=166 value=166 flags=inactive
     exposure_dynamic_framerate 0x009a0903 (bool)   : default=0 value=1
"""  # noqa: E501 - verbatim output of v4l2-ctl


class FakeV4L2:
    """Stand-in for v4l2-ctl: answers --list-ctrls, records --set-ctrl."""

    def __init__(self, listing=C310_CTRLS, missing=False):
        self.listing, self.missing, self.sets = listing, missing, []

    def __call__(self, cmd, **kw):
        import types

        if self.missing:
            raise FileNotFoundError("v4l2-ctl")
        if "--set-ctrl" in cmd:
            name, value = cmd[-1].split("=")
            self.sets.append((name, int(value)))
        return types.SimpleNamespace(returncode=0, stdout=self.listing)

    def last(self, name):
        return [v for n, v in self.sets if n == name][-1]


class FakeCapture:
    """Stand-in for cv2.VideoCapture of a 1280 × 960 camera at ~100 fps.

    Pixel value = column // 8.
    """

    def __init__(self, *args):
        self.props, self.n, self.released = {}, 0, False
        self.base = np.tile((np.arange(1280) // 8).astype(np.uint8)[None, :, None], (960, 1, 3))

    def isOpened(self):  # noqa: N802 - name of the OpenCV interface
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 1280,
            cv2.CAP_PROP_FRAME_HEIGHT: 960,
            cv2.CAP_PROP_FPS: 30,
        }.get(prop, 0)

    def read(self):
        time.sleep(0.01)
        self.n += 1
        frame = self.base.copy()
        frame[0, 0] = self.n % 256  # frame counter
        return True, frame

    def release(self):
        self.released = True


def _usb(cfg, v4l2):
    from qc.usb_camera import USBCameraSource, V4L2Controls

    return USBCameraSource(cfg, "0", FakeCapture, lambda dev: V4L2Controls(dev, run=v4l2))


def test_usb_camera_settings_for_the_c310():
    """Pi 5 + C310.

    1280 × 960 MJPG recorded, exposure in 100 µs units, no automatic frame-rate reduction, 50 Hz
    against flicker, white balance fixed; the automatic camera setup can control it.
    """
    from qc.config import CameraConfig

    v4l2 = FakeV4L2()
    cam = _usb(
        CameraConfig(
            source="usb:0", width=640, height=480, usb_capture=[1280, 960], exposure_us=2000
        ),
        v4l2,
    )
    try:
        assert cam.can_control and cam.path == "/dev/video0" and "1280×960 MJPG" in cam.info
        assert (
            cam.cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
            and cam.cap.props[cv2.CAP_PROP_BUFFERSIZE] == 1
        )
        assert cam.cap.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter.fourcc(*"MJPG")
        assert v4l2.last("power_line_frequency") == 1  # 50 Hz
        assert v4l2.last("auto_exposure") == 1 and v4l2.last("exposure_dynamic_framerate") == 0
        # 2 ms, gain ×1
        assert v4l2.last("exposure_time_absolute") == 20 and v4l2.last("gain") == 64
        assert (
            v4l2.last("white_balance_automatic") == 0
            and v4l2.last("white_balance_temperature") == 4000
        )
        # no edge fringes
        assert v4l2.last("sharpness") == 0 and v4l2.last("backlight_compensation") == 0
        assert cam.read() is not None  # first frame grabbed
        raw = cam.raw()
        assert raw is not None and raw.shape == (960, 1280, 3)  # full frame for the calibration
        cam.correction = type("Flip", (), {"apply": staticmethod(lambda f: f[:, ::-1])})()
        # the correction runs before the zoom/scaling (column 1279 // 8)
        assert cam.read()[5, 0, 0] == 159
        cam.correction = None
        cam.set_exposure(15000, 2.0)
        assert v4l2.last("exposure_time_absolute") == 150 and v4l2.last("gain") == 128
        cam.set_exposure(5_000_000, 9.0)  # clamped to the camera's ranges
        assert v4l2.last("exposure_time_absolute") == 10000 and v4l2.last("gain") == 255
        assert cam.exposure == (1_000_000, 9.0)
    finally:
        cam.close()
    assert cam.cap.released


def test_usb_camera_gives_the_newest_frame_and_zooms_in_software():
    from qc.config import CameraConfig

    cam = _usb(
        CameraConfig(source="usb:0", width=640, height=480, usb_capture=[1280, 960]), FakeV4L2()
    )
    try:
        f1 = cam.read()
        assert f1.shape == (480, 640, 3) and cam.last_age_s < 0.5
        time.sleep(0.15)  # the camera delivered several frames meanwhile – only the newest counts
        n_before = cam.cap.n
        f2 = cam.read()
        assert cam.cap.n - n_before <= 2 and f2 is not f1
        # 2× zoom: 640 × 480 of the 1280 × 960 frame, no upscaling
        cam.set_crop((0.25, 0.25, 0.5, 0.5))
        z = cam.read()
        assert z.shape == (480, 640, 3) and z[100, 1, 0] == 320 // 8 and z[100, 639, 0] == 959 // 8
    finally:
        cam.close()


def test_usb_camera_without_v4l2_ctl_and_with_old_control_names():
    from qc.config import CameraConfig
    from qc.usb_camera import V4L2Controls

    cam = _usb(CameraConfig(source="usb:0", exposure_us=2000), FakeV4L2(missing=True))
    try:
        assert not cam.can_control and "install v4l-utils" in cam.info
        cam.set_exposure(1000, 1.0)  # nothing to control – no error
        assert cam.cap.props[cv2.CAP_PROP_AUTO_EXPOSURE] == 1  # OpenCV's basic setting instead
    finally:
        cam.close()
    old = C310_CTRLS.replace("auto_exposure", "exposure_auto").replace(
        "exposure_time_absolute", "exposure_absolute"
    )
    old = old.replace("exposure_dynamic_framerate", "exposure_auto_priority")
    ctl = V4L2Controls("/dev/video0", run=FakeV4L2(old))
    assert ctl.has("exposure") and ctl.control("auto_exposure").name == "exposure_auto"
    assert ctl.control("dynamic_fps").name == "exposure_auto_priority" and not ctl.has(
        "focus_auto"
    )


def test_usb_source_plays_a_video_file(tmp_path):
    """usb:<file> – e.g. a recorded belt video.

    Runs through the same source (no camera controls).
    """
    from qc.camera import open_camera
    from qc.config import CameraConfig

    path = str(tmp_path / "belt.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"MJPG"), 30, (320, 240))
    for i in range(5):
        out.write(np.full((240, 320, 3), 40 * i, np.uint8))
    out.release()
    cam = open_camera(CameraConfig(source=f"usb:{path}", width=160, height=120, fps=200))
    try:
        assert not cam.is_device and cam.ctl is None and not cam.can_control
        assert cam.read().shape == (120, 160, 3)
    finally:
        cam.close()


def test_jpeg_warning_filter_drops_only_libjpeg_lines():
    """Only libjpeg's per-frame MJPG warnings (written straight to fd 2) are hidden."""
    import subprocess
    import sys

    code = (
        "import os, time\n"
        "from qc.usb_camera import quiet_jpeg_warnings\n"
        "quiet_jpeg_warnings()\n"
        "os.write(2, b'Corrupt JPEG data: 4 extraneous bytes before marker 0xd7\\n' * 500)\n"
        "os.write(2, b'real error\\n')\n"
        "time.sleep(0.3)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True
    )
    assert res.stderr == "real error\n"  # all 500 libjpeg lines dropped, the real error passed on
