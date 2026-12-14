"""Process control: camera loop, conveyor trigger, teach-in and inspection.

``QCSystem`` coordinates the components and owns the operating mode; the work is done by them:

    CameraSetup      (camera_setup.py)  camera profiles, automatic camera setup, focus assistant
    TeachIn          (teach.py)         reference images of a new part type
    QCModel          (model.py)         training and inspection of one part type
    inspect_part     (inspection.py)    several images per part, majority vote
    ResultStore      (results.py)       history, counters, feedback, CSV logs
    ModelImprovement (improvement.py)   continuous improvement from the operator's decisions
    DriftMonitor     (drift.py)         image quality compared with the learning phase

Two threads do the work, so the live image and the trigger never wait for an inspection::

    camera thread:  frame → trigger → 3 shots ──┐ queue (max. 3 parts)
    worker thread:  ◄───────────────────────────┘ inspect_part() → results / drift monitor

If the worker cannot keep up (queue full), the part is logged as not inspected and the
supervisor gets a notice. The web UI (``qc/web``) only calls the public methods of the system
and its components.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import archive as qa
from . import charts, tuning
from .alignment import resize_to_width
from .calibration import Calibrator
from .camera import CameraSource, FolderSource, SimulatorSource, check_fps, open_camera
from .camera_setup import CameraSetup
from .config import AppConfig
from .database import Database
from .drift import DriftMonitor
from .improvement import ModelImprovement
from .inspection import assess, inspect_part, merge_still, resting
from .lcd import PartDisplay
from .learning import KNOWN_BAD, LearningStore
from .model import MIN_REFERENCES, QCModel, standalone_levels
from .model_store import ModelStore
from .results import OUTCOME_TEXT, ResultStore
from .synthetic import PART_TYPES
from .teach import TeachIn
from .trigger import STILL_TOLERANCE, PartTrigger

PREVIEW_WIDTH = 640
QUEUE_PARTS = 3  # parts waiting for inspection before new ones are not inspected
MESSAGES_KEPT = 30
DRIFT_HINTS = {
    "sharpness": "The image is getting blurry. Clean the camera lens and check the focus.",
    "contrast": "The image contrast has changed. Check the lighting (lamp off, dirty or ageing).",
    "background": (
        "The belt / background brightness has changed. Check ambient light, clean the belt or "
        "backlight."
    ),
    "area": "Parts look bigger or smaller than when taught. Has the camera been moved?",
    "clipped": (
        "Bright reflections on the parts are overexposed – edges there cannot be measured "
        "exactly. Run the camera setup again (shorter exposure) or make the light more diffuse."
    ),
}
NOTICE_NO_CAMERA = "No camera image. Check the camera cable and restart the device."
NOTICE_SELECT_PART = "Select a part, or teach in a new part."
NOTICE_NOT_SHARP = (
    "The camera image is not sharp – the lens has to be focused once (setup technician). "
    "Detection is less precise until then."
)
NOTICE_NOT_STOPPED = (
    "{n} part(s) did not stop in the image centre and were photographed while moving. Check where "
    "the belt stops, or switch the capture mode to “part passes through” (setup area)."
)
NOTICE_SKIPPED = (
    "{n} part(s) could not be inspected because the system could not keep up. Slow the belt down."
)
PREVIEW_LABEL = {
    "idle": "READY",
    "camera_setup": "ADJUSTING CAMERA",
    "calibrating": "CALIBRATING",
    "learning": "LEARNING",
    "training": "TRAINING ...",
    "inspecting": "INSPECTION ACTIVE",
}


class QCSystem:
    """Coordinates camera, trigger, teach-in, inspection and the components.

    Owns the operating mode.
    """

    def __init__(self, cfg: AppConfig, camera: CameraSource):
        self.cfg = cfg
        self.camera = camera
        self.lock = threading.RLock()
        self.mode = "idle"
        self.model: QCModel | None = None
        self.messages: deque[dict[str, Any]] = deque(maxlen=MESSAGES_KEPT)
        self.trigger = PartTrigger(cfg.trigger, cfg.localization)
        self.teach = TeachIn(cfg.target_reference_count, cfg.localization)
        self.db = Database(cfg.storage.database) if cfg.storage.database else None
        self.results = ResultStore(cfg.storage, cfg.localization.work_width, self.db)
        self.drift = DriftMonitor(cfg.drift)
        self.preview_jpeg: bytes | None = None
        self.last_frame: np.ndarray | None = None
        self.last_raw: np.ndarray | None = None
        self.fps = 0.0
        self._frame_seq = 0
        self._frame_cv = threading.Condition()
        self._stop = threading.Event()
        # held while a frame is read and while the camera is replaced
        self._camera_lock = threading.Lock()
        self._manual = threading.Event()
        self._threads: list[threading.Thread] = []
        self._jobs: queue.Queue[tuple[list[np.ndarray], bool]] = queue.Queue(maxsize=QUEUE_PARTS)
        self._burst: dict[str, Any] | None = None
        self._last_folder_step = 0.0
        self.folder_interval = 1.0
        self.models = ModelStore(cfg.storage.models_dir)
        self.improve = ModelImprovement(
            cfg, self.models, self.lock, lambda: self.model, self._set_model, self.log
        )
        self.lcd = PartDisplay(cfg.lcd, self.log)  # piece counter + result on the LCD (if enabled)
        lc = cfg.lcd
        if lc.enabled:
            lcd_state = f"on (I2C bus {lc.bus}, text {lc.lcd_address}, backlight {lc.rgb_address})"
        else:
            lcd_state = (
                f'off – switch it on in {cfg.path or "config.json"}:  "lcd": {{"enabled": true}}'
            )
        self.log("info", f"LCD display: {lcd_state}")
        self.lcd.ready(self.part_count)
        self._attach_camera(camera)
        if self.calib.supported:
            self.log("info", self.calib.correction.describe())
        for section in cfg.ignored:
            self.log(
                "warn",
                f"config.json: section “{section}” belongs to the full version and is ignored.",
            )
        if getattr(camera, "info", ""):
            self.log("info", f"Camera: {camera.info}")
        self.log(
            "info",
            f"System started – camera: {camera.name}"
            + (f", {cfg.camera.mm_per_px} mm/px" if cfg.camera.mm_per_px else ""),
        )

    def _attach_camera(self, camera: CameraSource) -> None:
        """Uses ``camera`` for capturing, the automatic camera setup and the camera calibration."""
        self.camera = camera
        self.cam = CameraSetup(
            camera, self.cfg, self.trigger, self.log, self._wait_frames, lambda: self.last_raw
        )
        calibration_dir = Path(self.cfg.storage.models_dir).parent / "calibration"
        self.calib = Calibrator(
            camera, calibration_dir, self.log, self._wait_frames, self._calibrated
        )
        self._calibrated()

    def _calibrated(self) -> None:
        """The camera calibration changed: scale of the working image from the measured scale."""
        mm = self.calib.correction.mm_per_px
        if mm:
            raw = getattr(self.camera, "raw", lambda: None)()
            capture_w = raw.shape[1] if raw is not None else self.cfg.camera.width
            self.cfg.camera.mm_per_px = mm * capture_w / self.cfg.localization.work_width

    def calibration(self, action: str, **kw: Any) -> dict[str, Any]:
        """Setup area: a step of the camera calibration (only while nothing else runs)."""
        steps: dict[str, Callable[..., dict[str, Any]]] = {
            "view": self.calib.capture_view,
            "lens": self.calib.compute_lens,
            "scale": self.calib.measure_scale,
            "flat": self.calib.flat_field,
            "remove": self.calib.remove,
        }
        if action not in steps:
            raise ValueError(f"Unknown calibration step '{action}'.")
        with self.lock:
            self._require_idle()
            self.mode = "calibrating"
        try:
            return steps[action](**kw)
        finally:
            with self.lock:
                self.mode = "idle"

    def _require_idle(self) -> None:
        """Raises unless the system is idle (call under the lock).

        Mode changes and settings that affect the camera are only allowed from idle.
        """
        if self.mode != "idle":
            raise ValueError("Stop the current mode first.")

    def log(self, level: str, text: str) -> None:
        """Message for the UI (last 30) and the log file (``data/logs/qc.log``, see cli.py)."""
        self.messages.appendleft(
            {"t": datetime.now().strftime("%H:%M:%S"), "level": level, "text": text}
        )
        logging.getLogger("qc").log(
            {"error": logging.ERROR, "warn": logging.WARNING}.get(level, logging.INFO), text
        )

    # ------------------------------------------------------------------ properties
    @property
    def part_count(self) -> int:
        """Inspected parts (OK + NOK) since the last counter reset – the piece counter."""
        return int(self.results.counts["OK"] + self.results.counts["NOK"])

    @property
    def mm_per_px(self) -> float | None:
        """Scale of the working image.

        With digital zoom a pixel covers only the crop's fraction.
        """
        base = self.cfg.camera.mm_per_px
        return base * self.camera.crop[2] if base else None

    @property
    def shots_per_part(self) -> int:
        """Multi-shot is always on: at least 3 images per part (majority vote)."""
        return max(3, int(self.cfg.inspection.shots_per_part))

    # ------------------------------------------------------------------ threads
    def start(self) -> None:
        """Starts the camera thread and the inspection thread."""
        self._threads = [
            threading.Thread(target=self._camera_loop, name="qc-camera", daemon=True),
            threading.Thread(target=self._worker, name="qc-inspect", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        """Stops the threads and closes the camera."""
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        self.lcd.close()
        self.camera.close()

    def _read(self) -> np.ndarray | None:
        with self._camera_lock:
            raw = self.camera.read()
        if raw is not None:
            self.last_raw = raw
        return raw

    def _wait_frames(self, n: int, timeout: float = 5.0) -> None:
        with self._frame_cv:
            target = self._frame_seq + n
            self._frame_cv.wait_for(lambda: self._frame_seq >= target, timeout)

    def _camera_loop(self) -> None:
        """Camera thread: read frames, run the trigger, queue the shots of each part."""
        t_fps, n, last_preview = time.time(), 0, 0.0
        while not self._stop.is_set():
            frame = self._read()
            if frame is None:
                time.sleep(0.05)
                continue
            t_capture = time.time() - self.camera.last_age_s  # when the sensor saw it (belt speed)
            self.last_frame = frame
            with self._frame_cv:
                self._frame_seq += 1
                self._frame_cv.notify_all()
            part, manual = self._poll_trigger(frame, t_capture)
            if part is not None and self._burst is None:
                self._on_part(part, manual)
            n += 1
            if time.time() - t_fps >= 1.0:
                self.fps, t_fps, n = n / (time.time() - t_fps), time.time(), 0
            if time.time() - last_preview > 1.0 / max(0.5, self.cfg.ui.preview_fps):
                self._update_preview(frame)
                last_preview = time.time()

    def _poll_trigger(self, frame: np.ndarray, t_capture: float) -> tuple[np.ndarray | None, bool]:
        """Was a part captured in this frame?

        Returns:
            (image of the part or None, manual capture?)
        """
        active = self.mode in ("learning", "inspecting")
        part = (
            self._poll_belt(frame, t_capture, active)
            if self.camera.continuous
            else self._poll_folder()
        )
        manual = self._manual.is_set()
        if manual:
            self._manual.clear()
            if isinstance(self.camera, FolderSource) and self.mode == "learning":
                part = self.camera.next_part() if active else None
            else:
                part = frame if active else None
        return part, manual

    def _poll_belt(self, frame: np.ndarray, t_capture: float, active: bool) -> np.ndarray | None:
        """Conveyor: the trigger decides.

        Meanwhile the belt path is measured and burst shots collected.
        """
        fired = self.trigger.update(frame)
        if self.cam.path is not None and self.mode == "learning":
            with self.lock:
                self.cam.track(frame, t_capture)
        if self._burst is not None:
            self._continue_burst(frame)
        return frame if fired and active else None

    def _poll_folder(self) -> np.ndarray | None:
        """Image folder: one image per interval while inspecting."""
        if not isinstance(self.camera, FolderSource) or self.mode != "inspecting":
            return None
        if time.time() - self._last_folder_step <= self.folder_interval:
            return None
        self._last_folder_step = time.time()
        return self.camera.next_part()

    def _on_part(self, frame: np.ndarray, manual: bool) -> None:
        """A part was triggered: during inspection collect further shots while it passes."""
        # The part rests: stop-and-go belt (automatic capture) or a part laid under the camera
        # and captured with the button.
        resting = (self.cfg.trigger.mode == "still" and not manual) or (
            self.cfg.trigger.mode == "manual" and manual
        )
        averaging = resting and self.cfg.inspection.average_still
        if self.camera.continuous and (self.mode == "inspecting" or averaging):
            self._burst = {
                "shots": [frame],
                "n": max(2, self.cfg.inspection.average_frames)
                if averaging
                else self.shots_per_part,
                "pos": [self.trigger.position],
                "avg": averaging,
                "manual": manual,
            }
        else:
            self._submit([frame], manual)

    def _continue_burst(self, frame: np.ndarray) -> None:
        b = self._burst
        if b is None:
            return
        if self.trigger.part_complete and len(b["shots"]) < b["n"]:
            b["shots"].append(frame)
            b["pos"].append(self.trigger.position)
        # stop averaging once it moves
        moved = b["avg"] and resting(b["pos"], STILL_TOLERANCE) < len(b["pos"])
        if len(b["shots"]) >= b["n"] or not self.trigger.part_complete or moved:
            self._burst = None
            shots = merge_still(b["shots"], b["pos"], STILL_TOLERANCE) if b["avg"] else b["shots"]
            self._submit(shots, b["manual"])

    def _submit(self, shots: list[np.ndarray], manual: bool) -> None:
        """Hands a captured part to the inspection thread."""
        try:
            self._jobs.put_nowait((shots, manual))
        except queue.Full:
            if self.mode == "inspecting":
                self.results.add_skipped(self.model.name if self.model else "")
            self.log(
                "warn",
                "Inspection cannot keep up – part not inspected. Slow the belt down or increase "
                "the distance between the parts.",
            )

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                shots, manual = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._handle_part(shots, manual)
            except Exception as e:
                logging.getLogger("qc").exception("Inspection failed")
                self.log("error", f"Inspection of a part failed: {e}")

    def _handle_part(self, shots: list[np.ndarray], manual: bool = False) -> None:
        """Teach-in or inspection of one captured part (worker thread)."""
        with self.lock:
            if self.mode == "learning":
                if self.cam.path is not None:  # the path part is never a reference
                    # stopped belt: zoom from the still part
                    if not self.camera.continuous or manual:
                        self.cam.finish_path(None)
                        self.log("info", "Camera zoomed in on the part – capture the part again.")
                    return
                self._add_reference(shots[0])
                return
            model = self.model if self.mode == "inspecting" else None
        if model is not None:
            self._inspect(model, shots)

    def manual_capture(self) -> None:
        """Takes the next frame as a part (button in the UI, e.g. for a stopped belt)."""
        if self.mode not in ("learning", "inspecting"):
            raise ValueError("Manual capture is only available while teaching in or inspecting.")
        self._manual.set()

    # ------------------------------------------------------------------ preview
    def _update_preview(self, frame: np.ndarray) -> None:
        """Encode the live image for the web UI, with trigger lines and a status bar."""
        img = resize_to_width(frame, PREVIEW_WIDTH).copy()
        if not self.cam.draw_focus(img, frame) and self.camera.continuous:
            self.trigger.draw(img)
        label = PREVIEW_LABEL[self.mode]
        if self.mode == "learning":
            label += f" {self.teach.count}/{self.cfg.target_reference_count}"
        cv2.rectangle(
            img, (0, img.shape[0] - 26), (img.shape[1], img.shape[0]), (0, 0, 0), cv2.FILLED
        )
        cv2.putText(
            img,
            f"{label}   {self.fps:4.1f} fps",
            (8, img.shape[0] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(
            ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.ui.preview_quality)]
        )
        if ok:
            self.preview_jpeg = buf.tobytes()

    # ------------------------------------------------------------------ camera setup
    def start_camera_setup(self) -> None:
        """Step 1 of the automatic camera setup: ONE good part lies still under the camera."""
        with self.lock:
            self._require_idle()
            if not self.camera.can_control:
                raise ValueError(
                    "This camera source cannot be adjusted automatically (Pi camera or simulator "
                    "only)."
                )
            self.mode = "camera_setup"
        threading.Thread(
            target=self._run_camera_setup, name="qc-camera-setup", daemon=True
        ).start()

    def _run_camera_setup(self) -> None:
        """Static step of the automatic camera setup (runs in its own thread)."""
        if isinstance(self.camera, SimulatorSource):
            self.camera.hold_part(True)
        try:
            prof = self.cam.run()
            self.log(
                "ok",
                f"Camera adjusted: exposure {prof['exposure_us'] / 1000:.2f} ms, gain "
                f"{prof['gain']:.2f}"
                + (f", focus {prof['lens_position']:.2f} dpt" if prof["lens_position"] else "")
                + ". Next: let the parts run – the first one measures the belt direction and sets "
                "the zoom.",
            )
            for note in prof["notes"]:
                self.log("warn", note)
        except Exception as ex:
            self.log("error", f"Automatic camera setup failed: {ex}")
            self.cam.apply(self.model.camera_profile if self.model else None, force=True)
        finally:
            if isinstance(self.camera, SimulatorSource):
                self.camera.hold_part(False)
            with self.lock:
                if self.mode == "camera_setup":
                    self.mode = "idle"

    def cancel_camera_setup(self) -> None:
        """Ends the automatic camera setup; the camera returns to the active part's profile."""
        with self.lock:
            self.cam.pending_profile, self.cam.status = None, None
            if self.mode == "camera_setup":
                self.mode = "idle"
            self.cam.apply(self.model.camera_profile if self.model else None, force=True)

    def set_focus_assist(self, on: bool) -> None:
        """Switches the focus assistant (sharpness value in the live image) on or off."""
        self.cam.set_focus_assist(on)

    def set_belt_axis(self, axis: str) -> None:
        """Belt direction in the image – how the camera is mounted.

        "x" = left ↔ right (trigger bars vertical), "y" = top ↕ bottom (camera turned by 90°, bars
        horizontal). Saved in config.json.
        """
        if axis not in ("x", "y"):
            raise ValueError("Belt direction must be x (left ↔ right) or y (top ↕ bottom).")
        with self.lock:
            self._require_idle()
            self.cam.base_axis = axis
            model = self.model
            prof = model.camera_profile if model is not None else None
            if model is not None and prof and prof.get("axis") not in (None, axis):
                model.camera_profile = {**prof, "axis": axis}
                model.save_meta()
            self.cam.apply(model.camera_profile if model else None, force=True)
        text = "left ↔ right (bars vertical)" if axis == "x" else "top ↕ bottom (bars horizontal)"
        self._save_trigger_setting("axis", axis, f"Belt direction in the image: {text}")
        if model is not None:
            self.log(
                "warn",
                f"If the camera was turned: teach “{model.name}” in again (references, zoom).",
            )

    def set_fps(self, fps: Any, save: bool = False) -> dict[str, Any]:
        """Changes the camera's target frame rate live.

        ``save`` also writes it into config.json and re-opens the camera with it, as a restart of
        ``qc web`` would.
        """
        fps = check_fps(fps)
        with self.lock:
            self._require_idle()
            self.camera.set_fps(fps)
            self.cfg.camera.fps = fps
        saved = False
        if save:
            try:
                saved = self.cfg.persist("camera", "fps", fps)
            except OSError as e:
                self.log("warn", f"Camera FPS changed live but could not be saved: {e}")
            if saved:
                self.restart_camera()
        self.log(
            "ok",
            f"Camera target: {fps:g} fps"
            + (" – saved in config.json, camera restarted." if saved else "."),
        )
        return {"saved": saved, "restarted": saved}

    def restart_camera(self) -> None:
        """Closes the camera and opens it again with the current settings.

        The web server keeps running.
        """
        with self.lock:
            self._require_idle()
            # the camera thread is not inside read() while the camera changes
            with self._camera_lock:
                self.camera.close()
                try:
                    camera = open_camera(self.cfg.camera)
                except Exception:
                    self.log(
                        "error", "Camera restart failed – the camera is closed; restart qc web."
                    )
                    raise
                self._attach_camera(camera)
            if self.model is not None:
                self.cam.apply(self.model.camera_profile, force=True)
        self.log("ok", f"Camera restarted: {camera.name}")

    def set_trigger_mode(self, mode: str) -> None:
        """When the image is taken.

        "pass" = as the part crosses the image centre (continuous belt), "still" = once it rests in
        the centre band (stop-and-go belt), "manual" = only with the capture button (a part laid
        under the camera, no belt). Saved in config.json.
        """
        if mode not in ("pass", "still", "manual"):
            raise ValueError(
                "Capture mode must be pass (part passes through), still (part stops) or manual "
                "(button)."
            )
        with self.lock:
            self._require_idle()
            self.cfg.trigger.mode = mode
            self.trigger.armed, self.trigger.prev_pos, self.trigger.moving_captures = True, None, 0
            self.trigger.track.clear()
        text = {
            "pass": "while the part passes the centre",
            "still": "when the part rests in the centre",
            "manual": "only with the capture button (manual check)",
        }[mode]
        self._save_trigger_setting("mode", mode, f"Capture {text}")

    def _save_trigger_setting(self, key: str, value: str, text: str) -> None:
        try:
            saved = self.cfg.persist("trigger", key, value)
        except OSError as e:
            saved = False
            self.log("warn", f"Setting could not be saved in the configuration: {e}")
        self.log("ok", text + (" – saved." if saved else "."))

    # ------------------------------------------------------------------ teach-in
    def start_learning(self, name: str, auto_finish: bool = False) -> None:
        """Start the teach-in of a new part type.

        With ``auto_finish`` the model is created once the target number of parts is reached.
        """
        with self.lock:
            self._require_idle()
            self.teach.start(name, auto_finish)
            self.mode = "learning"
            self.cam.begin_teach_in()
            if self.cam.path is not None and not self.camera.continuous:
                self.cam.finish_path(None)
            if isinstance(self.camera, SimulatorSource):
                self.camera.force_good = True  # only good parts on the conveyor while learning
        self.log(
            "info",
            f"Learning mode started for “{self.teach.name}” – please feed "
            f"{self.cfg.target_reference_count} good parts.",
        )

    def _add_reference(self, frame: np.ndarray) -> None:
        if not self.teach.add(frame):
            self.log("warn", "Reference image discarded: no complete part detected.")
            return
        self.log("info", f"Reference image {self.teach.count} captured.")
        if self.teach.complete:
            self.finish_learning()

    def undo_reference(self, index: int | None = None) -> None:
        """Removes a reference image of the running teach-in (the last one or ``index``)."""
        with self.lock:
            i = self.teach.remove(index)
        self.log("info", f"Reference image {i + 1} removed.")

    def cancel_learning(self) -> None:
        """Cancels the teach-in; the captured references are discarded."""
        with self.lock:
            self.mode = "idle"
            self.teach.clear()
            self.cam.end_teach_in()
            self.cam.apply(self.model.camera_profile if self.model else None)
            if isinstance(self.camera, SimulatorSource):
                self.camera.force_good = False
        self.log("info", "Learning mode cancelled.")

    def finish_learning(self) -> None:
        """Trains the model from the captured references in the background."""
        with self.lock:
            if self.mode != "learning":
                raise ValueError("Learning mode is not active.")
            if self.teach.count < MIN_REFERENCES:
                raise ValueError(
                    f"At least {MIN_REFERENCES} reference images required (currently "
                    f"{self.teach.count})."
                )
            name, frames = self.teach.name, list(self.teach.captures)
            self.mode = "training"
            if isinstance(self.camera, SimulatorSource):
                self.camera.force_good = False
        threading.Thread(
            target=self._train, args=(name, frames), name="qc-training", daemon=True
        ).start()

    def _train(self, name: str, frames: list[np.ndarray]) -> None:
        """Train a model from the teach-in frames and make it active (runs in its own thread)."""
        try:
            model = QCModel.train(
                name, frames, self.cfg.localization, self.cfg.method, self.mm_per_px
            )
            prof = dict(self.cam.profile or {"auto": False, "crop": list(self.camera.crop)})
            edge = self.teach.edge_width()
            if edge is not None:
                prof["edge_width_px"] = round(edge, 2)
                prof["sharp"] = edge <= self.cfg.autosetup.edge_limit(
                    self.cfg.localization.work_width
                )
            model.camera_profile = prof
            model.calibration = self.calib.correction.stamp
            # a new teach-in starts fresh (no accepted parts of the old version); the old one can
            # be restored
            self.models.save(model, keep_previous=True, keep_side_data=False)
        except Exception as e:
            with self.lock:
                self.mode = "learning"
            self.log("error", f"Training failed: {e}")
            return
        with self.lock:
            self._set_model(model)
            self.teach.clear()
            self.cam.end_teach_in()
            self.mode = "idle"
        rep = model.report
        msg = f"Model “{name}” created ({rep['references_used']} references, "
        msg += f"{rep['train_time_s']} s)."
        if rep["references_skipped"]:
            msg += f" {len(rep['references_skipped'])} image(s) without a complete part skipped."
        self.log("ok", msg)
        for w in model.warnings():
            self.log("warn", w)
        if prof.get("sharp") is False:
            self.log(
                "warn",
                f"The image is not sharp (edges {prof['edge_width_px']} px wide, should be ≤ "
                f"{self.cfg.autosetup.edge_limit(self.cfg.localization.work_width):g}). Focus the "
                "lens once (focus assistant), then teach in again – detection is less precise "
                "this way.",
            )

    # ------------------------------------------------------------------ inspection
    def start_inspection(self, slug: str | None = None) -> None:
        """Starts the inspection (optionally after selecting the part type ``slug``)."""
        if slug:
            self.select_model(slug)
        with self.lock:
            if self.model is None:
                raise ValueError("No model selected.")
            self._require_idle()
            self.mode = "inspecting"
            self.lcd.ready(self.part_count)
        self.log("info", f"Inspection started with model “{self.model.name}”.")

    def stop_inspection(self) -> None:
        """Stops the inspection."""
        with self.lock:
            self._burst = None
            if self.mode == "inspecting":
                self.mode = "idle"
                self.log("info", "Inspection stopped.")
                self.lcd.stopped(self.part_count)

    def _inspect(self, model: QCModel, shots: list[np.ndarray]) -> dict[str, Any]:
        """Inspects one part and records the result.

        Runs outside the lock, so the UI stays responsive.
        """
        ic = self.cfg.inspection
        res, idx = inspect_part(model, shots, ic.confirm_margin, ic.tie_is_nok)
        mc = model.method_cfg
        levels = standalone_levels(mc) if mc.decision == "fusion" else {}
        assess(res, levels, ic.unsure_low, ic.unsure_high)
        if isinstance(self.camera, SimulatorSource):
            res.ground_truth = self.camera.current_defect or "ok"
        elif isinstance(self.camera, FolderSource):
            res.ground_truth = self.camera.current_file.name
        with self.lock:
            entry = self.results.add(res, shots[idx])
            if res.status != "NO_PART":
                self.drift.update(res.measurements)
            self.lcd.result(self.part_count, res.status, res.unsure)
        return entry

    # ------------------------------------------------------------------ models
    def _set_model(self, model: QCModel | None) -> None:
        self.model = model
        self.drift.reset(model.baseline if model else None)
        if model is not None:
            self.cam.apply(model.camera_profile)
            if self.calib.supported and model.calibration != self.calib.correction.stamp:
                self.log(
                    "warn",
                    f"“{model.name}” was taught with another camera calibration – teach it in "
                    "again (otherwise the images do not match and parts are rated wrongly).",
                )

    def select_model(self, slug: str) -> None:
        """Makes a saved part type the active one (camera profile included)."""
        model = self.models.load(slug)
        with self.lock:
            self._require_idle()
            self._set_model(model)
        self.log("info", f"Model “{model.name}” loaded.")

    def delete_model(self, slug: str) -> None:
        """Deletes a part type (not while it is being inspected or updated)."""
        self.models.path(slug)  # "Model not found" before anything changes
        with self.lock:
            if self.improve.running:
                raise ValueError("A model update is running – try again in a moment.")
            if self.model is not None and self.model.slug == slug:
                if self.mode == "inspecting":
                    raise ValueError(
                        "The active model cannot be deleted while inspection is running."
                    )
                self._set_model(None)
            self.models.delete(slug)
        self.log("info", f"Model “{slug}” deleted.")

    def _model(self, slug: str) -> QCModel:
        """The part type ``slug``.

        The active model, or loaded from its folder (call under the lock).
        """
        if self.model is not None and self.model.slug == slug:
            return self.model
        return self.models.load(slug)

    def set_sensitivity(self, slug: str, values: dict[str, float]) -> dict[str, float]:
        """Changes the sensitivity per method of a part type and saves it.

        Returns the new values.
        """
        self.models.path(slug)  # "Model not found" before taking the lock
        with self.lock:
            model = self._model(slug)
            model.set_sensitivity(values)
        self.log(
            "info",
            f"Sensitivity of “{model.name}”: "
            + ", ".join(f"{k} ×{v:g}" for k, v in model.sensitivity.items()),
        )
        return model.sensitivity

    def get_model(self, slug: str) -> QCModel:
        """The part type ``slug`` – the active instance if it is the active one."""
        with self.lock:
            return self._model(slug)

    def tune_model(
        self, slug: str, values: dict[str, Any], save: bool = False
    ) -> tuple[QCModel, bool, list[str]]:
        """Tuning Lab: changes settings of a part type (see tuning.py) and saves the model.

        Settings that change what was learned retrain it from its references as a new version (the
        previous one stays restorable). ``save`` also stores the recipe in config.json
        (``tuning_profiles``).

        Returns:
            (the changed model, was it retrained?, names of the changed settings)
        """
        if save and not self.cfg.path:
            raise ValueError("No config.json is loaded; the recipe can only be applied live.")
        with self.lock:
            self._require_idle()
            model = self._model(slug)
            retrained, changed = tuning.apply_values(model, values)
            if retrained:
                model = tuning.retrain(model)
                self.models.save(model, keep_previous=True)
            else:
                model.save_meta()
            if self.model is not None and self.model.slug == slug:
                self._set_model(model)
            if save:
                recipe = tuning.settings(model)
                try:
                    self.cfg.persist("tuning_profiles", slug, recipe)
                except OSError as e:
                    raise ValueError(
                        f"The recipe is active but could not be saved in config.json: {e}"
                    ) from e
                self.cfg.tuning_profiles[slug] = recipe
        if changed or save:
            what = ", ".join(changed) or "no change"
            self.log("info", f"Tuning of “{model.name}” {'saved' if save else 'applied'}: {what}")
        return model, retrained, changed

    def apply_saved_tuning(self, slug: str) -> tuple[QCModel, bool, list[str]]:
        """Applies the recipe of part type ``slug`` that is stored in config.json."""
        recipe = AppConfig.load(self.cfg.path).tuning_profiles.get(slug) if self.cfg.path else None
        if not isinstance(recipe, dict):
            raise ValueError(f"No saved tuning profile for {slug!r} in config.json.")
        return self.tune_model(slug, recipe)

    # ------------------------------------------------------------------ results
    def feedback(self, rid: str, verdict: str) -> dict[str, Any]:
        """Supervisor confirms/corrects a result.

        "OK" on a NOK result = the part is within the company's tolerance → it is accepted and
        learned with the next model update.
        """
        with self.lock:
            outcome = self.results.feedback(rid, verdict)
            entry = self.results.entry(rid)
            learning = self.improve.on_feedback(
                self.model, entry, self.results.frames.get(entry["image_id"]), outcome
            )
        text = (
            "accepted as good (within tolerance)"
            if "waiting" in learning and outcome == "false_alarm"
            else None
        )
        self.log(
            "warn" if outcome in ("false_alarm", "missed") else "info",
            f"Supervisor feedback for #{rid}: {text or OUTCOME_TEXT[outcome]}",
        )
        if learning.pop("start_update", False):
            self.improve.start(None, manual=False)
        return {"outcome": outcome, **learning}

    def archive_results(self, label: str = "") -> dict[str, Any]:
        """Batch finished.

        Pack all results into a ZIP, empty the results folder, reset counters.
        """
        with self.lock:  # results are written under this lock too → no half-written files
            if self.mode == "inspecting":
                raise ValueError("Please stop the inspection first.")
            if not label.strip() and self.model is not None:
                label = self.model.name
            extra = self._batch_files() if self.db is not None else None
            info = qa.create_archive(
                self.cfg.storage.results_dir, self.cfg.storage.archive_dir, label, extra
            )
            if self.db is not None:
                self.db.finish_batch(label, info["file"])
            self.results.reset()
            self.trigger.moving_captures = 0
            self.lcd.ready(0)
        s = info["summary"]
        self.log(
            "ok",
            f"Results archived as {info['file']} ({s['inspected']} parts, {s['nok']} NOK) – "
            "results folder cleared.",
        )
        return info

    # ------------------------------------------------------------------ parts database
    def _batch_files(self) -> dict[str, str]:
        """Files from the parts database for the batch's ZIP.

        Every part as CSV, the figures as JSON and the charts as SVG (open in any browser).
        """
        assert self.db is not None
        batch = self.db.current_batch()
        stats = self.db.stats(batch=str(batch))
        files = {
            "parts.csv": self.db.export_csv(batch),
            "charts/stats.json": json.dumps(stats, indent=2, ensure_ascii=False),
        }
        for name in charts.CHARTS:
            files[f"charts/{name}.svg"] = charts.render(name, stats)
        return files

    def part_image(self, part_id: int, kind: str) -> tuple[bytes, str] | None:
        """Image of a part from the database.

        "marked" (with the defects) or "original" → (bytes, mimetype). From the results folder,
        from the batch's ZIP archive after "Finish batch", or – parts whose images were not saved –
        from the recent history in memory.
        """
        if self.db is None or kind not in ("marked", "original"):
            return None
        row = self.db.part(part_id)
        if row is None:
            return None
        rel = row.get(kind)
        mime = "image/png" if (rel or "").endswith(".png") else "image/jpeg"
        if rel:
            path = Path(self.cfg.storage.results_dir) / rel
            if path.is_file():
                return path.read_bytes(), mime
            if row.get("archive"):
                data = qa.read_member(
                    self.cfg.storage.archive_dir, row["archive"], f"results/{rel}"
                )
                if data is not None:
                    return data, mime
        entry = next((h for h in self.results.history if h.get("part_id") == part_id), None)
        if entry is None:
            return None
        if kind == "marked" and entry["image_id"] in self.results.images:
            return self.results.images[entry["image_id"]][0], "image/jpeg"
        frame = self.results.frames.get(entry["image_id"])
        if kind == "original" and frame is not None:
            ok, buf = cv2.imencode(".png", frame)
            return (buf.tobytes(), "image/png") if ok else None
        return None

    def _model_named(self, name: str) -> QCModel:
        """The part type of that name (the active one if it is active)."""
        if self.model is not None and self.model.name == name:
            return self.model
        slug = next((m["slug"] for m in self.models.list() if m["name"] == name), None)
        if slug is None:
            raise ValueError(f"The part type “{name}” no longer exists.")
        return self.models.load(slug)

    def mark_defect(self, part_id: int, box: list[float], label: str) -> dict[str, Any]:
        """Parts overview.

        A defect marked by hand (box in the picture + name) on an inspected part. The part type
        learns to check that place more strictly and calls defects there by that name; the picture
        becomes a test part every later model update must still detect.
        """
        if self.db is None:
            raise ValueError("No parts database configured.")
        row = self.db.part(part_id)
        if row is None:
            raise ValueError("Part not found.")
        frame = self.part_frame(part_id)
        if frame is None:
            raise ValueError(
                "The picture of this part was not kept (OK parts are only kept while they are in "
                "the recent history). Inspect the part again and mark it right away."
            )
        if len(box) != 4:
            raise ValueError("Box must be [x, y, width, height].")
        model = self._model_named(str(row["model"]))
        with self.lock:
            self._require_idle()
            self.mode = "training"
        try:
            rule = model.learn_defect(frame, (box[0], box[1], box[2], box[3]), label)
            if model.path is not None:
                info = {"defects": [rule["label"]], "box": list(box), "part_id": part_id}
                rule["example"] = LearningStore(model.path).add(
                    KNOWN_BAD, frame, info, self.cfg.learning.max_known_bad
                )
            model.save_meta()
        except Exception:
            with self.lock:
                self.mode = "idle"
            raise
        with self.lock:
            self.mode = "idle"
            if self.model is not None and self.model.name == model.name:
                self.model = model
        name = f"“{rule['label']}” on “{model.name}”"
        if rule["detected_before"]:
            self.log(
                "ok",
                f"Defect {name} marked – it was already detected; defects there are now called by "
                "this name.",
            )
        elif rule["factor"]:
            self.log(
                "ok",
                f"Defect {name} learned: that place is now checked {rule['factor']:g}× more "
                "strictly – the example is detected, the good reference parts stay OK.",
            )
        else:
            self.log(
                "warn",
                f"Defect {name} could not be told apart from the normal variation of the good "
                "parts at that place (camera, light or the marking). It is kept as a test part "
                "and used to name defects found there.",
            )
        return rule

    def delete_defect_rule(self, slug: str, index: int) -> None:
        """Removes a hand-marked defect type from a part type."""
        model = (
            self.model
            if self.model is not None and self.model.slug == slug
            else self.models.load(slug)
        )
        if not 0 <= index < len(model.rules):
            raise ValueError("Marked defect not found.")
        rule = model.rules.pop(index)
        model.save_meta()
        self.log("info", f"Marked defect “{rule['label']}” removed from “{model.name}”.")

    def part_frame(self, part_id: int) -> np.ndarray | None:
        """The original (working-size) image of a part from the database, or None."""
        img = self.part_image(part_id, "original")
        if img is None:
            return None
        frame = cv2.imdecode(np.frombuffer(img[0], np.uint8), cv2.IMREAD_COLOR)
        return None if frame is None else resize_to_width(frame, self.cfg.localization.work_width)

    def reset_counts(self) -> None:
        """Resets counters and history (setup area)."""
        with self.lock:
            self.results.reset()
            self.trigger.moving_captures = 0
            self.lcd.ready(0)

    def set_sim(
        self,
        lighting: str | None = None,
        defect_rate: float | None = None,
        part_type: str | None = None,
        any_angle: bool | None = None,
    ) -> None:
        """Simulator settings from the setup area.

        Lighting, defect rate, part type, any rotation.
        """
        cam = self.camera
        if not isinstance(cam, SimulatorSource):
            raise ValueError("Only available in the simulator.")
        with self.lock:
            if defect_rate is not None:
                cam.defect_rate = float(np.clip(defect_rate, 0, 1))
            if part_type in PART_TYPES:
                cam.part_type = part_type
            if any_angle is not None:
                cam.cfg.sim_any_angle = bool(any_angle)
            if lighting in ("front", "back"):
                cam.set_lighting(lighting)
            else:
                cam.respawn()

    # ------------------------------------------------------------------ status
    def supervisor_notices(self) -> list[dict[str, Any]]:
        """Short plain-language hints for the operator screen (no technical details)."""
        m, n_moving, n_skipped = self.model, self.trigger.moving_captures, self.results.skipped
        drift = (
            {r["key"] for r in self.drift.state()["rows"] if r["warning"]}
            if m is not None
            else set()
        )
        checks = [
            (
                self.camera.continuous and self.fps == 0 and self.last_frame is None,
                "error",
                NOTICE_NO_CAMERA,
            ),
            (m is None and self.mode == "idle", "info", NOTICE_SELECT_PART),
            *[(key in drift, "warn", text) for key, text in DRIFT_HINTS.items()],
            (
                m is not None and (m.camera_profile or {}).get("sharp") is False,
                "warn",
                NOTICE_NOT_SHARP,
            ),
            (
                self.cfg.trigger.mode == "still" and n_moving > 0,
                "warn",
                NOTICE_NOT_STOPPED.format(n=n_moving),
            ),
        ]
        out = [{"level": level, "text": text} for show, level, text in checks if show]
        out += self.improve.notices(m)
        if n_skipped:
            out.append({"level": "error", "text": NOTICE_SKIPPED.format(n=n_skipped)})
        return out

    def status(self) -> dict[str, Any]:
        """Complete state for the UI (polled about once a second)."""
        m, fa, r = self.model, self.cam.focus, self.results
        return {
            "mode": self.mode,
            "camera": self.camera.name,
            "camera_info": getattr(self.camera, "info", ""),
            "fps": round(self.fps, 1),
            "camera_fps_target": round(self.cfg.camera.fps, 1),
            "armed": self.trigger.armed,
            "trigger_mode": self.cfg.trigger.mode,
            "continuous": self.camera.continuous,
            "model": m.summary() if m else None,
            "learning": {
                "name": self.teach.name,
                "count": self.teach.count,
                "target": self.teach.target,
                "minimum": MIN_REFERENCES,
                "auto_finish": self.teach.auto_finish,
                "path_pending": self.cam.path is not None,
            },
            "camera_setup": self.cam.status,
            "calibration": self.calib.state(),
            "camera_controls": self.cam.controllable,
            "camera_state": {
                **self.cam.state(),
                "auto": bool(m and (m.camera_profile or {}).get("auto")),
            },
            "mm_per_px": self.mm_per_px,
            "queue": self._jobs.qsize(),
            "skipped": r.skipped,
            "notices": self.supervisor_notices(),
            "setup_pin_required": bool(self.cfg.ui.setup_pin),
            "focus_assist": {"value": round(fa["value"], 1), "best": round(fa["best"], 1)}
            if fa
            else None,
            "counts": r.counts,
            "feedback": r.feedback_counts,
            "last_result": r.last_result,
            "messages": list(self.messages)[:12],
            "improvement": self.improve.state(),
            "settings": {
                "shots_per_part": self.shots_per_part,
                "rotation_search": self.cfg.localization.rotation_search,
            },
            "drift": self.drift.state(),
            "sim": {
                "lighting": self.camera.cfg.sim_lighting,
                "defect_rate": self.camera.defect_rate,
                "part_type": self.camera.part_type,
                "any_angle": self.camera.cfg.sim_any_angle,
            }
            if isinstance(self.camera, SimulatorSource)
            else None,
        }
