"""Camera abstraction.

Supported sources (``CameraConfig.source``):

* ``pi``            – Raspberry Pi camera via picamera2 (libcamera), fixed exposure
* ``usb:<index>``   – USB camera (UVC, e.g. Logitech C310), see ``usb_camera.py`` (also
                      ``usb:/dev/video0``, a video file or a stream URL)
* ``folder:<path>`` – plays back images from a folder (offline tests with real photos)
* ``sim``           – simulated conveyor with synthetic parts
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np

from .config import CameraConfig

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image(path: str | Path) -> np.ndarray:
    """BGR image from a file; a clear error instead of ``None`` for a missing or damaged file."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image '{path}'")
    return img


def check_fps(fps: Any) -> float:
    """Return ``fps`` as a float.

    Raises ValueError if it is not a number or outside the range all cameras support (1–60).
    """
    try:
        value = float(fps)
    except (TypeError, ValueError):
        raise ValueError("Camera FPS must be a number.") from None
    if not 1.0 <= value <= 60.0:
        raise ValueError("Camera FPS must be between 1 and 60.")
    return value


class CameraSource:
    """Base class: ``read()`` returns the next BGR image (or ``None``)."""

    name = "base"
    info = ""
    last_age_s = 0.0  # age of the last frame returned by read() (sensor exposure → now)
    # Sources with real parts moving on a conveyor → the trigger decides when to capture
    continuous = True

    def read(self) -> np.ndarray | None:  # pragma: no cover - interface
        """Next image (BGR) of the source, or None if none is available right now."""
        raise NotImplementedError

    def close(self) -> None:
        """Releases the camera."""

    # ---- camera controls for the automatic camera setup (qc/autosetup.py) ----
    # Sources that cannot be controlled (image folder, USB camera without v4l2-ctl) keep these
    # defaults.
    can_control = False  # exposure / gain / crop can be set by software
    has_autofocus = False  # focus motor (e.g. Camera Module 3)
    # current sensor crop (x, y, w, h as fractions of the sensor)
    crop: tuple[float, ...] = (0.0, 0.0, 1.0, 1.0)
    # read-only default; sources set their own
    last_metadata: Mapping[str, Any] = MappingProxyType({})

    def set_fps(self, fps: float) -> None:
        """Changes the target capture rate when the camera source supports it."""
        raise NotImplementedError

    def set_exposure(self, exposure_us: int, gain: float) -> None:
        """Fixed exposure time (µs) and analogue gain."""
        raise NotImplementedError

    def set_colour_gains(self, gains: Sequence[float] | None) -> None:
        """Fixed white balance (red, blue gains); None keeps the current one."""

    def set_crop(self, crop: Sequence[float]) -> None:
        """Digital zoom.

        Sensor region (x, y, w, h as fractions of the full sensor) scaled to the output size.
        """
        raise NotImplementedError

    def awb_start(self) -> None:
        """Starts the automatic white balance (camera setup measures it and then locks it)."""

    def awb_result(self) -> tuple[float, float] | None:
        """White balance found by ``awb_start`` (red, blue gains), or None."""
        return None

    def set_lens(self, position: float) -> None:
        """Moves the focus motor to a lens position (dioptres); no effect without a focus motor."""

    def af_start(self, window: Sequence[float]) -> None:
        """Starts an autofocus run on a window (x, y, w, h as fractions of the current image)."""

    def af_state(self) -> tuple[str, float | None]:
        """("scanning" | "focused" | "failed", lens position in dioptres)."""
        return "failed", None


class PiCameraSource(CameraSource):
    """Raspberry Pi camera (picamera2).

    Fixed sensor mode, exposure and white balance, optional autofocus.
    """

    name = "Raspberry Pi camera"

    def __init__(self, cfg: CameraConfig):
        from picamera2 import Picamera2  # only available on the Pi

        self.cam = Picamera2()
        kwargs = {}
        if cfg.sensor_mode:
            # fixed sensor readout, e.g. IMX219 1640×1232 (binned, full field of view)
            kwargs["sensor"] = {"output_size": tuple(int(v) for v in cfg.sensor_mode)}
        try:
            config = self.cam.create_video_configuration(
                main={"size": (cfg.width, cfg.height), "format": "RGB888"},
                controls={"FrameRate": cfg.fps},
                queue=False,
                **kwargs,
            )
        except TypeError:  # older picamera2 without the "sensor" argument
            config = self.cam.create_video_configuration(
                main={"size": (cfg.width, cfg.height), "format": "RGB888"},
                controls={"FrameRate": cfg.fps},
            )
        self.cam.configure(config)
        self.has_autofocus = "AfMode" in self.cam.camera_controls
        controls: dict[str, Any] = {}
        if cfg.exposure_us > 0:
            # Fixed exposure + gain → reproducible brightness.
            # A short exposure time reduces motion blur on the conveyor.
            controls.update(
                {
                    "AeEnable": False,
                    "ExposureTime": int(cfg.exposure_us),
                    "AnalogueGain": float(cfg.analogue_gain),
                }
            )
        if cfg.lock_white_balance:
            controls.update({"AwbEnable": False, "ColourGains": tuple(cfg.colour_gains)})
        if controls:
            self.cam.set_controls(controls)
        self.cam.start()
        time.sleep(0.5)
        self.sensor_info = self._describe(cfg)
        self.info = self.sensor_info + (
            ""
            if self.has_autofocus
            else ", fixed-focus lens (focus by turning the lens – use the focus assistant)"
        )
        if self.has_autofocus:  # camera with autofocus (e.g. Camera Module 3)
            try:
                if cfg.lens_position is None:
                    # auto: one focus run, then the lens stays
                    self.cam.set_controls({"AfMode": 1})
                    self.cam.autofocus_cycle()
                else:
                    # manual
                    self.cam.set_controls({"AfMode": 0, "LensPosition": float(cfg.lens_position)})
                    time.sleep(0.3)
                pos = self.cam.capture_metadata().get("LensPosition")
                if pos:
                    self.info += f", focus fixed at {pos:.2f} dioptres (≈ {100 / pos:.0f} cm)"
            except Exception as e:
                self.info += f", focus could not be set: {e}"

    def _describe(self, cfg: CameraConfig) -> str:
        """Sensor model and readout mode for the log (purely informative, never fails)."""
        try:
            props = self.cam.camera_properties
            model = props.get("Model", "?")
            conf = self.cam.camera_configuration()
            sensor = (
                conf.get("sensor") if isinstance(conf, dict) else getattr(conf, "sensor", None)
            ) or {}
            mode = (
                sensor.get("output_size")
                if isinstance(sensor, dict)
                else getattr(sensor, "output_size", None)
            )
            full = props.get("PixelArraySize")
            text = f"sensor {model}" + (f", readout {mode[0]}×{mode[1]}" if mode else "")
            crop = self.cam.capture_metadata().get("ScalerCrop")  # (x, y, w, h) on the pixel array
            if crop and full and crop[2] < 0.9 * full[0]:
                text += (
                    f" – field of view CROPPED to {crop[2]}×{crop[3]} of {full[0]}×{full[1]} (set "
                    "camera.sensor_mode, e.g. [1640, 1232] for the IMX219)"
                )
            return text + f", output {cfg.width}×{cfg.height}"
        except Exception as e:
            return f"sensor info unavailable ({e})"

    # ---- controls (applied by libcamera a few frames later; the caller waits for new frames) ----
    can_control = True

    def _crop_max(self) -> tuple[int, ...]:
        try:
            return tuple(self.cam.camera_controls["ScalerCrop"][1])  # (min, max, default)
        except Exception:
            w, h = self.cam.camera_properties.get("PixelArraySize", (0, 0))
            return 0, 0, w, h

    def set_fps(self, fps: float) -> None:
        """Pi camera: update the frame-rate control without restarting the web UI."""
        fps = check_fps(fps)
        self.cam.set_controls({"FrameRate": fps})

    def set_exposure(self, exposure_us: int, gain: float) -> None:
        """Pi camera: switches the automatic exposure off and sets exposure time and gain."""
        self.cam.set_controls(
            {"AeEnable": False, "ExposureTime": int(exposure_us), "AnalogueGain": float(gain)}
        )

    def set_colour_gains(self, gains: Sequence[float] | None) -> None:
        """Pi camera: switches the automatic white balance off and sets the colour gains."""
        if gains:
            self.cam.set_controls(
                {"AwbEnable": False, "ColourGains": (float(gains[0]), float(gains[1]))}
            )

    def set_crop(self, crop: Sequence[float]) -> None:
        """Digital zoom.

        The ISP reads only this part of the sensor and scales it to the output size.
        """
        mx, my, mw, mh = self._crop_max()
        x, y, w, h = crop
        rect = (int(mx + x * mw), int(my + y * mh), max(64, int(w * mw)), max(48, int(h * mh)))
        self.cam.set_controls({"ScalerCrop": rect})
        self.crop = tuple(float(v) for v in crop)

    def awb_start(self) -> None:
        """Pi camera: automatic white balance on."""
        self.cam.set_controls({"AwbEnable": True})

    def awb_result(self) -> tuple[float, float] | None:
        """Pi camera: colour gains of the last frame's metadata."""
        g = self.last_metadata.get("ColourGains")
        return (round(float(g[0]), 3), round(float(g[1]), 3)) if g else None

    def set_lens(self, position: float) -> None:
        """Pi camera with focus motor: manual focus at ``position`` dioptres."""
        if self.has_autofocus and position is not None:
            self.cam.set_controls({"AfMode": 0, "LensPosition": float(position)})  # 0 = manual

    def af_start(self, window: Sequence[float]) -> None:
        """Autofocus run on the part only.

        ``window`` = x, y, w, h as fractions of the current crop.
        """
        if not self.has_autofocus:
            return
        cx, cy, cw, ch = self.crop
        _, _, mw, mh = self._crop_max()
        # AfWindows are given relative to the ScalerCropMaximum rectangle
        x, y, w, h = window
        rect = (
            int((cx + x * cw) * mw),
            int((cy + y * ch) * mh),
            int(w * cw * mw),
            int(h * ch * mh),
        )
        self.cam.set_controls({"AfMode": 1, "AfMetering": 1, "AfWindows": [rect]})  # auto, windows
        self.cam.set_controls({"AfTrigger": 0})  # start

    def af_state(self) -> tuple[str, float | None]:
        """Pi camera: autofocus state and lens position from the last frame's metadata."""
        st = self.last_metadata.get("AfState")
        pos = self.last_metadata.get("LensPosition")
        state = (
            {2: "focused", 3: "failed"}.get(st, "scanning") if isinstance(st, int) else "scanning"
        )
        return state, (float(pos) if pos is not None else None)

    def read(self) -> np.ndarray | None:
        """Pi camera: newest frame (no buffered old frames).

        Also measures its age from the sensor timestamp.
        """
        # picamera2 "RGB888" delivers BGR byte order – matches OpenCV directly.
        # queue=False: always a fresh frame, never one that waited in a buffer while the Pi was
        # busy.
        # last_age_s = time since the sensor exposed it → exact timing of the reject pulse.
        req = self.cam.capture_request()
        try:
            frame: np.ndarray = req.make_array("main")
            self.last_metadata = req.get_metadata()
            ts = self.last_metadata.get("SensorTimestamp")
        finally:
            req.release()
        self.last_age_s = max(0.0, (time.monotonic_ns() - ts) / 1e9) if ts else 0.0
        if self.last_age_s > 1.0:  # clock domains differ – do not trust it
            self.last_age_s = 0.0
        return frame

    def close(self) -> None:
        """Pi camera: stops and closes the camera."""
        self.cam.stop()
        self.cam.close()


class FolderSource(CameraSource):
    """Each image in the folder corresponds to one part (one call = one part)."""

    name = "Image folder"
    continuous = False

    def __init__(self, folder: str, loop: bool = True):
        self.files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXT)
        if not self.files:
            raise RuntimeError(f"No images found in '{folder}'")
        self.loop = loop
        self.idx = 0
        self.current = cv2.imread(str(self.files[0]))

    @property
    def current_file(self) -> Path:
        """File of the image shown at the moment."""
        return self.files[(self.idx - 1) % len(self.files)] if self.idx else self.files[0]

    def next_part(self) -> np.ndarray | None:
        """Next image of the folder (starts again at the first one unless ``loop`` is False)."""
        if self.idx >= len(self.files):
            if not self.loop:
                return None
            self.idx = 0
        self.current = cv2.imread(str(self.files[self.idx]))
        self.idx += 1
        return self.current

    def read(self) -> np.ndarray | None:
        """Image folder: the current image (the folder advances with ``next_part``)."""
        time.sleep(0.05)
        return self.current


class SimulatorSource(CameraSource):
    """Simulated conveyor.

    Parts move through the image from left to right (front light or backlight, simulated exposure,
    zoom and focus for the automatic camera setup).
    """

    name = "Simulator"
    NOISE_FRAMES = (
        8  # sensor noise frames reused in turn (new random numbers per frame cost ~14 ms)
    )

    def __init__(self, cfg: CameraConfig, seed: int | None = None):
        from . import synthetic

        self.syn = synthetic
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.size = (min(cfg.width, 960), int(min(cfg.width, 960) * cfg.height / cfg.width))
        self.light = cfg.sim_lighting  # lighting currently switched on
        self._backgrounds: dict[str, np.ndarray] = {}
        self.part_type = cfg.sim_part_type
        self.defect_rate = cfg.sim_defect_rate
        self.force_good = False  # teach-in: only good parts on the belt
        # simulated camera controls (brightness ∝ exposure × gain, nominal = 4000 µs × 1.0)
        self.exposure: tuple[float, float] = (float(cfg.exposure_us or 4000), cfg.analogue_gain)
        self.crop = (0.0, 0.0, 1.0, 1.0)
        self.has_autofocus = bool(cfg.sim_autofocus)
        self.defocus = float(cfg.sim_defocus)
        self.hold = False  # part lies still in the middle (camera setup)
        self._af: int | None = None  # frames until the simulated autofocus run is finished
        self.last_metadata = {}
        h, w = self.size[1], self.size[0]
        self._noise = [
            self.rng.normal(0, 2.5, (h, w, 3)).astype(np.float32) for _ in range(self.NOISE_FRAMES)
        ]
        self._spawn()
        self.last_time = 0.0

    def _background(self, light: str) -> np.ndarray:
        if light not in self._backgrounds:
            self._backgrounds[light] = self.syn.belt_background(self.size, light, self.rng)
        return self._backgrounds[light]

    def respawn(self) -> None:
        """Next part (e.g. after a simulator setting changed)."""
        self._spawn()

    def _spawn(self) -> None:
        defect = None
        if not self.force_good and self.rng.random() < self.defect_rate:
            defect = str(self.rng.choice(self.syn.DEFECTS))
        self.part = self.syn.make_part(self.part_type, defect, self.rng)
        self._layers: dict[tuple[str, float], tuple[Any, ...]] = {}
        self.x = -200.0
        self.y = 240 + self.rng.uniform(-25, 25)
        if self.cfg.sim_any_angle:
            self.angle = self.rng.uniform(0, 360)
        else:
            self.angle = self.rng.uniform(-6, 6) + (180 if self.rng.random() < 0.5 else 0)
        self.gap = self.rng.integers(0, 20)
        self._stopped, self._stop_left = False, 0  # stop-and-go belt (sim_stop_frames)

    def _layer(self, light: str) -> tuple[Any, ...]:
        key = (light, self.crop[2])
        if key not in self._layers:
            self._layers[key] = self.syn.render_layers(
                self.part, light, self.size[0] / 640.0 / self.crop[2] * self.cfg.sim_part_scale
            )
        return self._layers[key]

    # ---- simulated camera controls ----
    can_control = True
    NOMINAL = 4000.0

    def set_fps(self, fps: float) -> None:
        """Simulator: frame pacing reads cfg.fps on every frame."""
        fps = check_fps(fps)
        self.cfg.fps = fps

    def set_exposure(self, exposure_us: int, gain: float) -> None:
        """Simulator: brightness scales with exposure × gain."""
        self.exposure = (float(exposure_us), float(gain))

    def set_crop(self, crop: Sequence[float]) -> None:
        """Simulator: digital zoom on the simulated belt."""
        self.crop = tuple(float(v) for v in crop)

    def awb_result(self) -> tuple[float, float] | None:
        """Simulator: the configured colour gains."""
        g = self.cfg.colour_gains
        return float(g[0]), float(g[1])

    def set_lens(self, position: float) -> None:
        """Simulator: lens position 4.0 dioptres is sharp, anything else is blurred."""
        if self.has_autofocus and position is not None:
            self.defocus = 0.0 if abs(position - 4.0) < 0.05 else 2.0

    def af_start(self, window: Sequence[float]) -> None:  # noqa: ARG002 - same signature as the base
        """Simulator: an autofocus run takes a few frames and then ends sharp."""
        if self.has_autofocus:
            self._af = 4  # "scanning" for a few frames

    def af_state(self) -> tuple[str, float | None]:
        """Simulator: autofocus state and lens position."""
        if not self.has_autofocus:
            return "failed", None
        return ("scanning", None) if self._af else ("focused", 4.0)

    def hold_part(self, on: bool) -> None:
        """Camera setup in the simulator: a good part lies still under the camera."""
        self.hold = on
        if on:
            self.force_good = True
            self._spawn()
            self.x = 320.0
        else:
            self.force_good = False
            self._spawn()

    @property
    def current_defect(self) -> str | None:
        """Defect of the simulated part in the image (None = good part).

        The ground truth in the result log.
        """
        return self.part.defect

    def set_lighting(self, lighting: str) -> None:
        """Simulator setting (UI): front light or backlight."""
        self.cfg.sim_lighting = lighting
        self.light = lighting
        self._spawn()

    def read(self) -> np.ndarray | None:
        """Simulator: renders the next frame of the conveyor.

        Includes part position, lighting, exposure, zoom and focus.
        """
        # Limit the frame rate so the simulator does not max out the CPU
        wait = 1.0 / max(1, self.cfg.fps) - (time.time() - self.last_time)
        if wait > 0:
            time.sleep(wait)
        self.last_time = time.time()
        if self._af:
            self._af -= 1
            if not self._af:
                self.defocus = 0.0
        if self._stop_left:
            self._stop_left -= 1  # part rests in the image centre
        elif not self.hold:
            self.x += self.cfg.sim_speed_px
            if self.cfg.sim_stop_frames and not self._stopped and self.x >= 320:
                self.x, self._stopped, self._stop_left = 320.0, True, int(self.cfg.sim_stop_frames)
        if self.x > 840 + self.gap * self.cfg.sim_speed_px:
            self._spawn()
        cx, cy, f = self.crop[0] * 640.0, self.crop[1] * 480.0, self.crop[2]
        pose = ((self.x - cx) / f, (self.y - cy) / f, self.angle)  # world → zoomed output
        img = self.syn.compose(
            self.part,
            pose,
            self.light,
            self.size,
            self.rng,
            layers=self._layer(self.light),
            background=self._background(self.light),
            noise=self._noise[int(self.rng.integers(self.NOISE_FRAMES))],
        )
        k = self.exposure[0] * self.exposure[1] / self.NOMINAL
        if abs(k - 1.0) > 1e-3:
            img = np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)
        if self.defocus > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.defocus)
        return img


def open_camera(cfg: CameraConfig) -> CameraSource:
    """Camera source for ``camera.source``: sim, pi, usb:<n> or folder:<path>."""
    src = cfg.source
    if src == "sim":
        return SimulatorSource(cfg)
    if src == "pi":
        return PiCameraSource(cfg)
    if src.startswith("usb:"):
        from .usb_camera import USBCameraSource, quiet_jpeg_warnings  # imports this module

        dev = src[4:]
        if cfg.usb_format.upper() == "MJPG" and (dev.isdigit() or dev.startswith("/dev/video")):
            quiet_jpeg_warnings()
        return USBCameraSource(cfg, src[4:])
    if src.startswith("folder:"):
        return FolderSource(src[7:])
    raise ValueError(f"Unknown camera source '{src}'")
