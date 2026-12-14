"""Central configuration.

All parameters live in dataclasses and can be overridden via a JSON file
(``config.json``). Fields that are not specified keep their default value.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class CameraConfig:
    """Camera source, resolution, exposure and white balance (plus the simulator settings)."""

    source: str = "sim"  # sim, pi, usb:<n> or folder:<path to images>
    width: int = 1280
    height: int = 960
    fps: float = 20.0
    # A fixed exposure is essential for reproducible images (see "controlled lighting").
    # 0 = automatic (only useful for first tests).
    exposure_us: int = 4000
    analogue_gain: float = 1.0
    lock_white_balance: bool = True
    colour_gains: tuple[float, float] = (1.6, 1.6)
    # Focus (only cameras with autofocus, e.g. Camera Module 3):
    # None = focus ONCE at start-up on what is under the camera, then keep the lens fixed.
    # A number = fixed lens position in dioptres (1 / distance in m, e.g. 4.0 = 25 cm).
    # Continuous autofocus is never used – it would refocus between parts.
    lens_position: float | None = None
    # Sensor mode (Pi camera): the raw readout of the sensor, scaled by the ISP to width × height.
    # Camera Module v2 (IMX219): [1640, 1232] = 2×2 binned, FULL field of view, less noise.
    # None = libcamera chooses (beware: 1920×1080 on the IMX219 is a CROP of the image centre).
    sensor_mode: list[int] | None = None
    # USB camera (source "usb:<n>"): the camera records in usb_capture (e.g. the Logitech C310's
    # full
    # 1280 × 960) and the program scales it to width × height – the margin is used for the digital
    # zoom.
    # None = record directly in width × height. MJPG allows the full frame rate at high
    # resolutions.
    usb_capture: list[int] | None = None
    usb_format: str = "MJPG"  # "MJPG" or "YUYV" (uncompressed, often only a few fps at full size)
    usb_white_balance_k: int = 4000  # fixed colour temperature in kelvin (with lock_white_balance)
    # The camera's own sharpening puts bright/dark fringes along edges and shifts the measured
    # edge.
    # 0 = off (best for measuring), None = leave the camera's setting.
    usb_sharpness: int | None = 0
    # Mains frequency of the lighting – the camera avoids flicker stripes: 50 (Europe), 60
    # (America), 0 = off
    power_line_hz: int = 50
    # Scale for reporting dimensions in mm: millimetres per pixel of the working image
    # (localization.work_width) at the FULL field of view, i.e. without digital zoom (the zoom
    # of a part type is taken into account automatically). Measure it once: length of a part
    # in mm / its length in px in the working image. None = everything in pixels.
    mm_per_px: float | None = None
    # Simulator
    sim_lighting: str = "front"  # "front" (front light) or "back" (backlight)
    sim_part_type: str = "A"  # "A" 2 holes, "B" hole + slot, "C" triangle, "D" square
    sim_any_angle: bool = False  # parts arrive in any rotation (0–360°)
    sim_defect_rate: float = 0.3
    sim_speed_px: float = 14.0  # conveyor speed per frame
    sim_defocus: float = 0.0  # simulated lens blur (Gaussian sigma in px)
    sim_part_scale: float = 1.0  # < 1 = camera mounted higher (parts appear smaller)
    sim_autofocus: bool = False  # simulate a camera with focus motor (Camera Module 3)
    sim_stop_frames: int = (
        0  # stop-and-go belt: each part rests this many frames in the image centre
    )


@dataclass
class LocalizationConfig:
    """Finding the part and bringing it into the normalised pose."""

    # "auto" detects whether the part is brighter or darker than the background
    polarity: str = "auto"  # "auto" | "bright" | "dark"
    min_part_area_ratio: float = 0.02  # minimum part area relative to the image
    # An object inside the image counts as a part only if it differs this much (grey levels) from
    # its
    # surroundings – patches of belt texture or noise on an empty belt do not
    min_part_contrast: float = 25.0
    # Blur used only for fast part localization. Keep this separate from inspection
    # representations so small surface defects are never blurred away before they are measured.
    # 0 = no blur; odd values >= 3 are Gaussian kernel sizes.
    detection_blur: int = 5
    border_margin_px: int = 4  # part must not touch the image border
    canvas_margin_ratio: float = 0.12  # margin around the aligned part
    use_ecc_refine: bool = True  # sub-pixel fine alignment via ECC
    # What the fine alignment uses as datum: "outline" (outer contour, like datum edges on a
    # drawing – displaced holes cannot hide their offset), "all" (outline + holes) or
    # "auto" (outline, except for round parts, whose outline carries no rotation information)
    ecc_datum: str = "auto"
    # Rotation search: "full" (0–360°, any shape/orientation), "flip" (0°/180° only – parts
    # guided mechanically, faster) or "off" (parts always arrive in the same orientation)
    rotation_search: str = "full"
    # Accept parts lying upside down (mirror image)? Sensible for flat parts with
    # through holes; keep False if the mirrored part counts as a different part.
    allow_mirror: bool = False
    work_width: int = 640  # internal working resolution (width)
    # Uneven light (one side of the part brighter): part and background brightness are estimated
    # locally (smoothed over a sixth of the part size) instead of once for the whole part, so edges
    # are found at the same place everywhere. Models taught before keep the global normalisation.
    shading_correction: bool = True


@dataclass
class TriggerConfig:
    """Conveyor trigger: when the picture of a part is taken."""

    # Capture as soon as the part is fully visible and inside the centre band
    center_band_ratio: float = 0.12
    # Conveyor direction: "x" (left↔right) or "y" (top↔bottom)
    axis: str = "x"
    # "pass": capture when the part crosses the image centre (also while it moves);
    # "still": stop-and-go belt – capture only once the part rests in the centre band (sharp
    # image).
    # A part that does not stop is still captured when it leaves the band (and counted).
    # "manual": no belt – lay a part under the camera and capture it with the button; nothing is
    # captured automatically.
    mode: str = "pass"
    still_frames: int = 3  # "still": frames without movement before the capture
    detect_width: int = 320  # resolution for the fast part detection
    rearm_frames: int = 3  # frames without a centred part before re-arming


@dataclass
class MethodConfig:
    """Inspection methods, their image representations and the decision rule."""

    # Enabled inspection methods (combined with OR → one method NOK = part NOK)
    methods: list[str] = field(default_factory=lambda: ["geometry", "edge", "diff", "pca"])
    # Image representation per method (see qc/representations.py)
    diff_representation: str = "norm"
    pca_representation: str = "edges"

    # --- Geometry: holes + outline ---
    hole_min_area_px: int = 40
    pos_tol_px: float = 6.0  # minimum position tolerance
    dia_tol_ratio: float = 0.10  # minimum diameter tolerance (relative)
    tol_sigma: float = 4.0  # tolerance = max(minimum tolerance, k·σ from learning)
    rim_edge_threshold: float = 0.25  # edge ratio on the hole rim → "not drilled through"
    shape_tol_ratio: float = 0.25  # aspect-ratio tolerance (slot/cut-out)
    outline_min_area_px: int = 80  # minimum area of an outline deviation
    # Absolute tolerances from the drawing (used instead of the learned ones once the
    # camera is calibrated in mm). None = use the learned tolerances.
    pos_tol_mm: float | None = None  # max. hole position deviation
    dia_tol_mm: float | None = None  # max. hole diameter deviation (±)

    # --- Edges: contour, radius, roughness, chamfer (values for 640 px working width) ---
    edge_tol_px: float = 1.2  # minimum tolerance of the edge position (contour, corner radius)
    edge_rough_px: float = 0.5  # minimum tolerance of the edge roughness (RMS of the edge jitter)
    edge_band_tol: float = (
        0.08  # minimum tolerance of the edge band (chamfer), share of the part contrast
    )
    edge_min_run_px: float = 8.0  # a deviation counts only over at least this length of the edge
    edge_band_run_px: float = (
        24.0  # … for the chamfer: deburring changes over longer stretches than a nick
    )

    # --- Reference screening (teach-in) ---
    # Every reference is compared with the OTHER references (leave-one-out). A reference that
    # stands out clearly – usually a defective part taught in by mistake – is excluded and
    # reported. Without this, one bad reference loosens the thresholds of the statistical
    # methods many times over and the model becomes blind to that kind of defect.
    screen_references: bool = True
    screen_k: float = 5.0  # outlier: value > median + k · robust spread (MAD)
    screen_max_ratio: float = 0.25  # exclude at most this share of the references

    # --- Decision: how the methods are combined ---
    # "fusion": a method decides on its own only above its "standalone" level; below that
    #           (score 1.0 … standalone) at least two methods must agree.
    # "or":     any method with score ≥ 1 → NOK (most sensitive, most false alarms)
    decision: str = "fusion"
    geometry_standalone: float = 1.0  # geometry measurements are reliable → decide alone
    diff_standalone: float = 1.0
    edge_standalone: float = 1.0  # edge measurements are reliable → decide alone
    pca_standalone: float = 1.5  # ML alone only if clearly above its threshold

    # --- Reference image comparison (difference map) ---
    diff_z_threshold: float = 6.0
    diff_sigma_floor: float = 0.04
    diff_blur: int = 5
    diff_min_area_px: int = 30

    # --- PCA anomaly detection (ML) ---
    pca_size: int = 96  # width of the downscaled image
    pca_variance: float = 0.95
    pca_margin: float = 1.5  # threshold = margin · max(leave-one-out score)
    pca_residual_threshold: float = 0.25


@dataclass
class StorageConfig:
    """Where models, results and archives are stored, and which images are kept."""

    models_dir: str = "data/models"
    results_dir: str = "data/results"
    archive_dir: str = "data/archive"  # ZIP archives of finished batches
    database: str = (
        "data/qc.sqlite"  # SQLite database of every inspected part (parts overview), "" = none
    )
    save_ok_images: bool = False
    save_nok_images: bool = True
    history_size: int = 50


@dataclass
class InspectionConfig:
    """Several images per part and the majority vote."""

    # Always several images of the same part while it passes the camera, majority vote – random
    # false alarms (dust, a reflection, sensor noise) disappear. Fixed, minimum 3 (5 is possible).
    # To save time, the 2nd/3rd image is only evaluated when the 1st is not CLEARLY good.
    shots_per_part: int = 3
    confirm_margin: float = (
        0.5  # 1st image clearly good = every method score below this (half its threshold)
    )
    tie_is_nok: bool = True  # with an even number of shots: tie → NOK (safe side)
    # Trigger mode "still": the shots of the resting part are averaged into one low-noise image
    # (teach-in and inspection) instead of being voted on.
    average_still: bool = True
    # … this many images of the resting part are averaged (noise ÷ √n); more = more exact, slower
    average_frames: int = 8
    # "Unsure": the highest score relative to its decision level lies in this band around the limit
    # (1.0) – the part is rated OK or NOK as usual but marked for a second look (overview, LCD
    # amber).
    unsure_low: float = 0.8
    unsure_high: float = 1.25


@dataclass
class LearningConfig:
    """Continuous improvement from the operator's decisions."""

    # Continuous improvement (qc/learning.py): the operator accepts NOK parts that are within the
    # company's tolerance ("Result wrong?"); the model learns these deviations as acceptable.
    enabled: bool = True
    # update the model automatically once this many accepted parts are waiting (in the background,
    # inspection keeps running); 0 = only with the button in the setup area
    update_after: int = 5
    max_waiting: int = 100  # accepted parts kept until the next update
    max_known_bad: int = 100  # confirmed defective parts kept for the release check


@dataclass
class DriftConfig:
    """Image-quality drift monitor."""

    window: int = 20  # parts in the rolling window
    contrast_tol: float = 0.15  # ±15 % contrast part ↔ belt (lighting ageing, exposure)
    background_tol: float = 20.0  # grey levels (ambient light, dirty belt/backlight)
    area_tol: float = 0.03  # ±3 % part area (camera distance/zoom changed)
    sharpness_tol: float = 0.25  # −25 % edge steepness (focus, motion blur)
    clipped_tol: float = (
        1.0  # % of the part overexposed more than in the learning phase (reflections)
    )


@dataclass
class AutoSetupConfig:
    """Automatic camera setup."""

    def edge_limit(self, work_width: int) -> float:
        """Widest edge (10–90 % rise, px) that still counts as sharp at this working resolution."""
        return self.edge_width_max_px * work_width / 640.0

    # Automatic camera setup when a part type is taught in (see qc/autosetup.py)
    enabled: bool = True
    target_level: float = 225.0  # 99.5th percentile of part + surroundings after the setup
    min_exposure_us: int = 100
    max_exposure_us: int = 8000  # upper limit before the belt speed is known
    max_gain: float = 4.0  # more gain = more noise; above that "more light needed"
    min_gain: float = (
        1.0  # lowest gain factor (Pi cameras: 1.0; USB: factor of the default gain, may be < 1)
    )
    # Mains frequency of the lighting (0 = off). Lamps on mains flicker at twice this frequency;
    # the exposure is then a whole multiple of that period (50 Hz → 10 ms, 20 ms), so every image
    # gets the same light. Needs max_exposure_us ≥ one period.
    flicker_free_hz: int = 0
    max_blur_px: float = 0.5  # motion blur limit in output pixels (after zoom)
    max_zoom: float = 2.5  # IMX219 1640×1232 readout → ≥ 656 sensor px for 640 output px
    margin_along: float = (
        2.0  # crop length along the belt = 2.0 × part size (room for the trigger)
    )
    margin_across: float = 1.6  # crop width across the belt = 1.6 × part size (position scatter)
    edge_width_max_px: float = (
        3.0  # 10–90 % edge rise above this = image not sharp (at 640 px working width)
    )


@dataclass
class UIConfig:
    """Web UI: setup PIN, preview rate and quality."""

    # PIN for the setup area (sensitivity, models, focus assistant, archives, simulator).
    # The supervisor screen needs no PIN. "" = setup area without PIN. CHANGE THE DEFAULT.
    setup_pin: str = "1234"
    setup_timeout_min: int = 30  # setup area locks itself after this idle time
    preview_fps: float = 12.0  # live image in the browser (lower = less CPU, e.g. 5 on a Pi 3)
    preview_quality: int = 75  # JPEG quality of the live image


@dataclass
class LCDConfig:
    """Grove-LCD RGB Backlight (16 × 2, I²C).

    Piece counter and result next to the conveyor (qc/lcd.py).
    """

    enabled: bool = False
    bus: int = 1  # I²C bus of the Raspberry Pi (pins 3/5 = bus 1)
    lcd_address: int | str = "0x3e"  # text controller
    rgb_address: int | str = "0x30"  # backlight: 0x30 = display version 5, 0x62 = older versions
    line1: str = "Part {n}"  # {n} = running number of the inspected part
    ok_text: str = "OK"
    nok_text: str = "NOT OK"
    no_part_text: str = "No part"
    unsure_text: str = "CHECK"  # close to the limit: "CHECK: OK" / "CHECK: NOT OK" in orange
    ready_text: str = "Ready"
    stopped_text: str = "Stopped"
    # OK (green) / NOT OK (red) stays this long; without a new part the display then turns blue
    # ("Ready"). 0 = the result stays until the next part.
    result_seconds: float = 5.0


@dataclass
class AppConfig:
    """Complete configuration (``config.json``).

    Unknown keys and invalid values are reported, not ignored.
    """

    camera: CameraConfig = field(default_factory=CameraConfig)
    localization: LocalizationConfig = field(default_factory=LocalizationConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    method: MethodConfig = field(default_factory=MethodConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    inspection: InspectionConfig = field(default_factory=InspectionConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    autosetup: AutoSetupConfig = field(default_factory=AutoSetupConfig)
    lcd: LCDConfig = field(default_factory=LCDConfig)
    target_reference_count: int = 15
    # Optional per-part tuning recipes mirrored from the browser Tuning Lab.
    # Model metadata remains the runtime source of truth; this makes recipes portable.
    tuning_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Sections of older versions that were found in the file and ignored (logged at start-up)
    ignored: list[str] = field(default_factory=list, repr=False)
    # File the configuration was loaded from – settings changed in the UI are written back there
    path: str = field(default="", repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Configuration as a plain dict (without the internal fields)."""
        d = asdict(self)
        d.pop("ignored")
        d.pop("path")
        return d

    def persist(self, section: str, key: str, value: Any) -> bool:
        """Writes one setting into the config file and reads it back to verify it.

        All other entries of the file are kept. Returns False if no file is loaded; OSError if
        the file could not be written or does not hold the value afterwards.
        """
        if not self.path:
            return False
        p = Path(self.path)
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        data.setdefault(section, {})[key] = value
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(p)  # atomic: a crash never leaves half a config file
        if json.loads(p.read_text(encoding="utf-8")).get(section, {}).get(key) != value:
            raise OSError(f"{p}: {section}.{key} was not saved correctly")
        return True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        """Validated configuration from a dict.

        Sections of version 1 are dropped and listed in ``ignored``.
        """
        data = dict(data)
        ignored = sorted(k for k in REMOVED_SECTIONS if data.pop(k, None) is not None)
        data.pop("ignored", None)
        data.pop("path", None)
        cfg: AppConfig = _merge(cls(), data)
        cfg.ignored = ignored
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path | None) -> AppConfig:
        """Configuration from a JSON file (defaults if it does not exist).

        The file is kept for ``persist``.
        """
        if path is None or not Path(path).exists():
            cfg = cls()
        else:
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise ConfigError(
                    f"{path}: not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}"
                ) from None
            cfg = cls.from_dict(data)
        cfg.path = str(path) if path is not None else ""
        return cfg

    def validate(self) -> None:
        """Clear error messages for typical mistakes instead of strange behaviour later."""
        errors: list[str] = []
        self._check_camera(errors)
        self._check_inspection(errors)
        self._check_devices(errors)
        if errors:
            raise ConfigError("Configuration error(s):\n  - " + "\n  - ".join(errors))

    def _check_camera(self, errors: list[str]) -> None:
        cam, loc = self.camera, self.localization
        if not (cam.source in ("sim", "pi") or cam.source.startswith(("usb:", "folder:"))):
            errors.append(
                f"camera.source = {cam.source!r} – allowed: sim, pi, usb:<n>, folder:<path>"
            )
        _at_least(errors, "camera.width", cam.width, 160)
        _at_least(errors, "camera.height", cam.height, 120)
        _at_least(errors, "camera.fps", cam.fps, 1)
        _at_least(errors, "camera.exposure_us", cam.exposure_us, 0)
        if cam.sensor_mode is not None and len(cam.sensor_mode) != 2:
            errors.append("camera.sensor_mode – must be [width, height], e.g. [1640, 1232]")
        _one_of(errors, "camera.usb_format", cam.usb_format, ("MJPG", "YUYV"))
        _one_of(errors, "camera.power_line_hz", cam.power_line_hz, (0, 50, 60))
        _at_least(errors, "localization.work_width", loc.work_width, 160)
        _one_of(
            errors, "localization.rotation_search", loc.rotation_search, ("full", "flip", "off")
        )
        _one_of(errors, "localization.ecc_datum", loc.ecc_datum, ("auto", "outline", "all"))
        if not valid_detection_blur(loc.detection_blur):
            errors.append(
                f"localization.detection_blur = {loc.detection_blur!r} – must be 0 (off) or an "
                "odd kernel size from 3 to 31"
            )
        _one_of(errors, "trigger.axis", self.trigger.axis, ("x", "y"))
        _one_of(errors, "trigger.mode", self.trigger.mode, ("pass", "still", "manual"))
        _at_least(errors, "trigger.still_frames", self.trigger.still_frames, 2)

    def _check_inspection(self, errors: list[str]) -> None:
        from .methods import METHODS
        from .representations import REPRESENTATIONS

        m = self.method
        for name in m.methods:
            _one_of(errors, "method.methods[]", name, tuple(METHODS))
        _one_of(
            errors, "method.diff_representation", m.diff_representation, tuple(REPRESENTATIONS)
        )
        _one_of(errors, "method.pca_representation", m.pca_representation, tuple(REPRESENTATIONS))
        _one_of(errors, "method.decision", m.decision, ("fusion", "or"))
        _at_least(errors, "method.screen_k", m.screen_k, 2.0)
        if not 0 < m.screen_max_ratio <= 0.5:
            errors.append(
                f"method.screen_max_ratio = {m.screen_max_ratio!r} – must be > 0 and ≤ 0.5"
            )
        _at_least(errors, "inspection.shots_per_part", self.inspection.shots_per_part, 3)
        _at_least(errors, "target_reference_count", self.target_reference_count, 3)
        _at_least(errors, "learning.update_after", self.learning.update_after, 0)

    def _check_devices(self, errors: list[str]) -> None:
        auto, lcd = self.autosetup, self.lcd
        _at_least(errors, "autosetup.max_zoom", auto.max_zoom, 1.0)
        _one_of(errors, "autosetup.flicker_free_hz", auto.flicker_free_hz, (0, 50, 60))
        if not 0 < auto.min_gain <= auto.max_gain:
            errors.append(
                f"autosetup.min_gain = {auto.min_gain!r} – must be > 0 and ≤ autosetup.max_gain"
            )
        for key in ("lcd_address", "rgb_address"):
            value = getattr(lcd, key)
            try:
                valid = 0x03 <= int(str(value), 0) <= 0x77  # the usable 7-bit I2C addresses
            except ValueError:
                valid = False
            if not valid:
                errors.append(f'lcd.{key} = {value!r} – must be an I2C address such as "0x3e"')
        if "{n}" not in lcd.line1:
            errors.append(f"lcd.line1 = {lcd.line1!r} – must contain {{n}} (the part number)")


def _one_of(errors: list[str], path: str, value: object, allowed: tuple[object, ...]) -> None:
    if value not in allowed:
        errors.append(f"{path} = {value!r} – allowed: {', '.join(map(str, allowed))}")


def _at_least(errors: list[str], path: str, value: object, minimum: float) -> None:
    if not isinstance(value, (int, float)) or value < minimum:
        errors.append(f"{path} = {value!r} – must be a number ≥ {minimum}")


def valid_detection_blur(value: object) -> bool:
    """0 (no blur) or an odd Gaussian kernel size from 3 to 31."""
    return isinstance(value, int) and (value == 0 or (3 <= value <= 31 and value % 2 == 1))


class ConfigError(ValueError):
    """Invalid configuration – the message names the setting and the allowed values."""


# Sections of the full version that the core version no longer has. An existing config.json
# with these sections still loads; the sections are ignored and reported once at start-up.
REMOVED_SECTIONS = ("lighting", "self_learning", "io", "calibration")


def _merge(obj: Any, data: dict[str, Any], strict: bool = True) -> Any:
    """Recursively overwrite the fields of a dataclass with values from ``data``.

    Unknown keys (typos) are reported instead of being silently ignored (``strict=False``: skipped
    – used for settings stored inside older models).
    """
    known = {f.name for f in fields(obj)}
    unknown = sorted(k for k in data if k not in known)
    if unknown and strict:
        raise ConfigError(
            f"Unknown setting(s) in {type(obj).__name__}: {', '.join(unknown)} – known: "
            f"{', '.join(sorted(known))}"
        )
    for f in fields(obj):
        if f.name not in data:
            continue
        current = getattr(obj, f.name)
        value = data[f.name]
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value, strict)
        elif isinstance(current, tuple) and isinstance(value, list):
            setattr(obj, f.name, tuple(value))
        else:
            setattr(obj, f.name, value)
    return obj
