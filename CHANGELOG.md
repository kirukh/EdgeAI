# Changelog

## 2.10.2 – code clean-up (2026-12-14)

- Project paused: the preset configs, the optimisation-lab docs and its workflow are removed; `config.example.json`
  is the only template.
- Fixed: `tuning_profiles` in `config.py` was commented out by a stray `\n` (per-part profiles were rejected);
  `set_fps` of the Pi camera sat in the camera base class; `qc archive` without results ended with a traceback.
- `detection_blur` and the frame rate are validated in one place (`AppConfig.validate`, `camera.check_fps`);
  saving the config checks that the value was really written.
- Tuning Lab: logic moved from the web route into `qc/tuning.py` (validates every value before changing anything),
  routes now in `setup_api.py`; the unused experiment DELETE route is gone; UI texts in English.
- Synthetic data: camera effects (motion blur, defocus, glare) bundled in `CameraEffects`, one `random_shot` for
  the generator and the evaluation.
- Dead code removed (write-only counters, unused parameters, redundant checks).
- Code standard: PEP 8 via `ruff format` (99 characters) and an extended `ruff check` rule set, PEP 257 docstrings
  in the Google convention, `mypy --strict` – applied to every file.
- Documentation rewritten: `docs/INSTALL.md` is a step-by-step guide from a new Raspberry Pi (no previous knowledge
  needed); new `docs/DEVELOPER_GUIDE.md` (architecture, project history, workflow, open tasks); README with Tuning Lab,
  camera calibration and configuration sections; screenshots taken again with the current UI.
- `config.example.json` lists every setting again (the `edge` method, the `lcd` section, `storage.database`,
  `camera.usb_sharpness` and other entries added since 2.4 were missing); the installer writes the chosen camera (`pi`, `usb:0`, `sim`) into `config.json`.

## 2.10.1 (2026-12-01)

- Charts sheet: the chart of the last parts in order is removed – the totals (results per part type, defect types)
  are what is needed. Also no longer in the batch ZIP.

## 2.10.0 – charts (2026-12-01)

- **Charts sheet** in the parts overview – tabs at the bottom switch between the sheets like in a spreadsheet
  workbook (📋 Parts / 📊 Charts); the part type and batch filters apply to both:
  - results per part type: OK / NOK / unsure / no part as stacked bars, with the NOK rate;
  - defect types: how many parts had which defect (a part counts once per type), most frequent first;
  - the last parts in order (up to 200, grouped into columns) – runs and trends of NOK parts become visible.
  Refreshed every 3 s while parts of the current batch are inspected; each chart can be downloaded as SVG.
- *Finish batch* puts the batch's charts and figures into the ZIP: `charts/results.svg`, `charts/defects.svg`,
  `charts/timeline.svg`, `charts/stats.json`.
- `qc/charts.py`: SVG charts without a plotting library, light and dark colour scheme.

## 2.9.0 – detail view of a part with every measured value (2026-12-01)

- **Detail view** in the parts overview: a click on a part opens it full-screen – large marked picture (holes
  labelled H1, H2 …), summary, defects, and tables of **every measured value**, in **mm** (calibrated camera, unit
  switch) or px:
  - holes: nominal and measured Ø, Δ Ø, offset from the nominal position (x/y as tooltip), each with its tolerance
    and a bar showing how much of the tolerance is used;
  - edges per contour (outline, each cut-out): largest contour deviation (+ proud / − missing), roughness and
    chamfer band, each with its tolerance;
  - surface comparison and ML: largest deviating area / residual against the limit.
  ◀ ▶ (or arrow keys) step through the list, Esc closes.
- The methods return what they measured (`MethodResult.measurements`); stored with every part in the database
  (`methods` column) together with the scale (`mm_per_px`, added to existing databases automatically).

## 2.8.0 – parts database, parts overview, unsure results, defects marked by hand (2026-12-01)

- **SQLite database** (`qc/database.py`, `storage.database` = `data/qc.sqlite`): every inspected part is a row
  (time, part type, model version, result, unsure, margin, reason, defects, method scores, shots, pictures,
  supervisor feedback), grouped into batches. *Finish batch* closes the batch, puts its rows as `parts.csv` into the
  ZIP archive; pictures of archived parts are read from the ZIP. CSV logs and archives stay as before.
- **Parts overview** (`/parts`, *📋 Parts* on the operator screen and in the setup area): table of all parts,
  filtered by part type (drop-down of every part type inspected so far), result (OK / NOK / unsure / no part) and
  batch; picture, defects and method scores of a part; refreshes itself while parts are inspected.
- **Unsure results:** highest score relative to its decision level between 80 % and 125 % (`inspection.unsure_low`,
  `unsure_high`) → still OK/NOK, but marked: operator screen "UNSURE – please check", LCD orange `CHECK: OK`,
  pictures kept, own filter in the overview.
- **Defects marked by hand** (overview → *✎ Mark a defect*, setup PIN): box + name on an inspected part. The part type
  checks that place more strictly (smallest increase that detects the example while the good references stay clean
  with 20 % margin), names defects found there, and keeps the picture as a test part for the release check of
  later updates. Listed and removable under *Models*. Simulated: corner radius +3 px 0 → 100 % detected at that
  corner, other corners unchanged, no false alarms.
- `Defect.name`: defects can carry a name given by the operator.

## 2.7.0 – exact edges and holes under real light (2026-11-30)

Measured with simulated parts; every change is kept only where it measurably helps.

- **Uneven light:** part and background brightness are estimated **locally** (smoothed over a sixth of the part
  size, robust against scratches and reflections) instead of once per part (`localization.shading_correction`).
  With 30 % more light on one side, the hole position scattered by 0.16 px over 24 placements – now 0.009 px
  (without gradient 0.01 px); the worst edge deviation of a good part 0.13 → 0.03 px; scratches under uneven light
  45 → 80 % detected (part type E). Under even light detection is unchanged within the measuring noise.
- **Holes:** the sub-pixel hole edge is cut halfway between the brightness inside the hole and the material
  **around this hole** – the diameter under a 30 % brightness gradient scattered by 0.14 px, now 0.016 px.
- **Edge band (chamfer):** compared with the surface 14–18 px inside the edge (was 9–12 px, inside a wide chamfer
  itself): chamfers 4–6 px too wide 72 → 92–100 %, an 11 px chamfer 0 → 100 % detected.
- **Overexposed reflections:** the share of overexposed part area is monitored (drift monitor, "Overexposed part
  area", `drift.clipped_tol` 1 %); the operator gets a hint to shorten the exposure or diffuse the light.
- Simulator: edge defect `hole_burr` (material standing into a hole) – found by the edge check at the hole (100 %).
- Models taught before keep their measuring (global levels, old edge-band geometry) – teach in again to use it.
- Measured and **not** built, because the simulation showed no gain: a circle fit for holes (the local-level
  moments already reach 0.01–0.02 px, burrs are found by the edge check), alignment at full resolution and cubic
  interpolation (0.155 vs 0.156 px).

## 2.6.0 – accuracy before speed: camera calibration, uncompressed full-resolution images (2026-11-30)

- **Camera calibration** (`qc/calibration.py`, setup area → *Camera calibration*), once per camera set-up:
  - **lens distortion** from ~15 pictures of a printed checkerboard (`api/calibration/board.svg`, A4 at 100 %):
    every frame is undistorted before anything else. Simulated: a mild webcam distortion (k1 = −0.08) made the
    measured hole position scatter by 0.8 px over 27 positions in the picture, without distortion 0.01 px; a strong
    one (k1 = −0.25) is corrected from 26 px to 0.5 px error over the whole picture;
  - **flat field** from a white sheet: the darker image corners are brightened, edges get the same contrast
    everywhere (an overexposed sheet lowers the exposure by itself);
  - **scale** from the board flat on the belt → dimensions and tolerances in mm (`camera.mm_per_px` is set from it).
  Stored in `data/calibration`; part types remember the calibration they were taught with and a warning asks to
  teach them in again after a change.
- USB camera: the camera's own **sharpening is switched off** (`camera.usb_sharpness` 0, default of the C310: 24) –
  it puts bright/dark fringes along edges; backlight compensation off.
- Stop-and-go / manual capture: **8 images** of the resting part are averaged instead of 3
  (`inspection.average_frames`); only the images before the part moves again are used.
- Preset `config.pi5_usb_c310.json`: **uncompressed YUYV at the full 1280 × 960** (7.5 fps – enough for the
  stop-and-go and manual modes; MJPG compression blurs edges in 8 × 8 blocks), working width 1280, no digital zoom
  (it would only enlarge pixels). About 3.5 × the computing time of 640 px (≈ 0.1 s per image on a Pi 5).
- `camera.fps` may be a fraction (7.5).

## 2.5.1 – everything in English (2026-11-20)

- LCD texts are English by default: `Part <n>` / `OK` / `NOT OK` / `No part` / `Ready` / `Stopped` (still
  configurable in the `lcd` section of config.json).
- The installation guide is now English and up to date (`docs/INSTALL.md`, replaces `docs/INSTALL.de.md`): git
  clone, Raspberry Pi 5 + USB camera, LCD display, capture modes, updating with `git pull`.

## 2.5.0 – LCD piece counter (2026-11-20)

- Fix: the backlight of display version 5 (address 0x30) stayed dark or blinked. Its chip has other registers than
  the older PCA9633 (0x62): colour in 0x06/0x07/0x08, LED mode in 0x04 (written with the red value before, which
  switched the LEDs off or to blinking). Both versions are now driven as in Seeed's library.
- **Grove-LCD RGB Backlight** (16 × 2, I²C) next to the conveyor (`qc/lcd.py`, section `lcd` in config.json):
  line 1 `Teil <n>` = running number of the inspected part (OK + NOK since the last counter reset), line 2 `OK` /
  `NOT OK` / `Kein Teil`; backlight green / red / amber, blue while ready. Written by its own thread – the
  inspection never waits for the display; a missing display is reported once and ignored. Texts and I²C addresses
  are configurable (`rgb_address` 0x30 for display version 5, 0x62 for older ones). Counter reset and "batch
  finished" start again at 0. Enabled in the preset `config.pi5_usb_c310.json`.
- The display is **reset** (text controller initialised like after power-on, text cleared, backlight chip reset)
  every time `qc web` starts – nothing another program left on it remains; when `qc web` ends it is cleared and
  switched dark. `qc lcd-test` also leaves it cleared and dark.
- `qc lcd-test`: runs through every state of the display (blue ready, green OK, blue again, red NOT OK, amber no
  part, blue stopped) to check the wiring and the colours.
- Backlight blue whenever nothing happens: inspection stopped (`Gestoppt`), waiting for a part, or no new part
  for `lcd.result_seconds` (default 5 s) after an OK (green) / NOT OK (red) – then line 2 shows `Bereit` again.

## 2.4.1 – manual check (2026-11-16)

- **Capture mode `manual`** (`trigger.mode`, setup area → "Take the picture"): no belt – lay a part under the camera
  and press *Capture* (operator screen, or the space bar). Nothing is captured automatically. The 3 images of the
  resting part are averaged, then the part is inspected as usual; teach-in works the same way, one capture per
  good part.

## 2.4.0 – edge inspection, free working resolution, averaging at standstill (2026-11-16)

- **New method `edge`** (`qc/methods/edge.py`, enabled by default) for milled and deburred parts: a brightness
  profile across the edge every 2 px along the nominal contour (outline and cut-outs) gives
  - the sub-pixel **edge position** → wrong corner radius, burr, nick (`Edge contour / radius deviates`),
  - the **roughness** of the edge → unclean milled edge (`Edge not clean`),
  - the **band behind the edge** relative to the surface → deburred too deep or not at all
    (`Chamfer / deburring deviates`).
  Tolerances per contour point from the good parts, bounded by leave-one-out; deviations accepted by the operator
  are tolerated locally. 2 ms per part. Models taught before keep their methods – teach in again to use it.
  Simulated parts (640 px, 0 false alarms in 900 good parts): radius ±5 px of 14 px 100 %, rough edge 100 %,
  chamfer 4–6 px too wide 82–100 % (weakest along brush marks). Without `edge`: chamfer 0 %, rough edge ~45 %.
- **Working resolution is free**: all pixel settings of the methods scale with `localization.work_width`
  (identical results at 640 px). Preset `config.pi5_usb_c310.json` now works at **960 × 720**.
- **Trigger mode `still`**: the 3 shots of the resting part are averaged into one image with less noise (teach-in
  and inspection, `inspection.average_still`); a part that did not stop is voted on as before.
- Simulator: part type `E` (rounded corners, chamfer) and the edge defects `radius`, `rough_edge`, `chamfer`.
- Setup page shows the sensitivity sliders of the methods a model really has.

## 2.3.1 – fine-tuning for the Pi 5 + C310 (2026-11-16)

- **Flicker-free exposure** (`autosetup.flicker_free_hz`, `autosetup.min_gain`): lamps on 50 Hz mains flicker at
  100 Hz; the automatic camera setup now chooses an exposure that is a whole multiple of 10 ms, so all shots of a
  part get the same light. The gain makes up the difference, for USB cameras also below the default gain.
- Trigger mode `still`: the automatic setup no longer shortens the exposure for the belt speed – the part is
  captured at standstill.
- Every log line appeared twice in the terminal (a library configured the root logger) – fixed.
- Preset `config.pi5_usb_c310.json`: exposure 10 ms (max 20 ms), flicker-free 50 Hz, `still_frames` 4,
  preview 15 fps. Benchmark on the Pi 5: 30 ms per inspection at 640 × 480.

## 2.3.0 – Raspberry Pi 5 + USB camera (Logitech C310) (2026-11-11)

- **USB camera source** `qc/usb_camera.py` (replaces the minimal OpenCV source):
  - records in `camera.usb_capture` (C310: full 1280 × 960, `usb_format` MJPG) and scales every frame to the working
    size `width × height`; the margin is used for the **digital zoom** of the automatic camera setup (software crop);
  - a grabber thread keeps only the **newest** frame – USB cameras queue frames, the inspection never gets an old one;
  - exposure (100 µs units), gain, fixed white balance (`usb_white_balance_k`), mains frequency (`power_line_hz`,
    the C310 ships at 60 Hz) and the automatic frame-rate reduction are set with `v4l2-ctl` under the names the camera
    reports (also the older kernel names); without v4l-utils the camera runs with OpenCV's basic settings;
  - libjpeg's per-frame warning "Corrupt JPEG data: N extraneous bytes before marker" (the C310 pads its MJPG
    frames; the image is fine) is filtered from stderr and counted – it flooded the terminal;
  - the **automatic camera setup** now also works with a USB camera (exposure, gain, zoom);
  - `usb:<video file or URL>` is read through the same source (real-time playback, no controls).
- `config.pi5_usb_c310.json`: preset for the Pi 5 + C310 (stop-and-go capture mode, detect width 320, zoom ≤ 2×).
- `deploy/install.sh --usb`: no picamera2, installs v4l-utils, checks the group video, lists the USB cameras, uses the
  preset; the autostart takes the camera from config.json (was always `--camera pi`). `deploy/run.sh` passes its
  arguments on.
- `qc web`: a camera that cannot be opened gives a clear message with what to check (was a Python traceback).
- Removed `build/` (a packaging leftover committed by mistake in 2.2.0) and added it to `.gitignore`.
- 4 new tests against a stand-in for the C310 (control list as the camera reports it) and a recorded video file.
  The inspection is unchanged (golden master identical).

## 2.2.0 – code quality: refactoring, strict types, docstrings (2026-10-23)

No change to the inspection: a golden master of 428 parts (4 synthetic scenarios incl. any rotation and backlight,
both stop-and-go videos, save/load and a model update with release check) gives identical results – status,
defects and every method score – before and after every step.

- **Double work removed:** the outline check and the image comparison found the regions of the same image twice
  (`connectedComponentsWithStats` for the defects and again for the largest region) – now one pass. Measured gain is
  small (≈ 1.5 % per image, 14.9 → 14.7 ms on a PC, single thread): these were the cheap calls; most of the time
  stays in the alignment (≈ 64 %), which was already optimised – `rotation_search: "flip"` is the big lever there.
- **Structure:** `qc/methods.py` (810 lines) → package `qc/methods/` (`base`, `geometry`, `diff`, `pca`), public
  names unchanged. `qc/model_store.py` (`ModelStore`): finding, loading, listing, saving and deleting models – one
  place for "Model not found" instead of five copies. `system.py`: `_require_idle()` instead of six copies of the
  idle check, the operator notices as a table of conditions, trigger polling split into belt and image folder.
- **Dead code removed:** `SimulatorSource.MM_PER_PX`, `MODES`, an unused argument of `_rim_edge`.
- **Types:** `mypy --strict` was at 300 findings (133 functions without annotations, 73 generic types without
  element types) – now 0, and `strict = true` in `pyproject.toml`, so CI keeps it that way.
- **Docstrings:** 213 added – every module, class and public function/method (PEP 257); ruff checks it (`D1`).
- `body()` of the web API returns `{}` for a JSON body that is not an object (was an error 500).
- README: standards table and project structure updated.

## 2.1.7 – capture mode "still" for a stop-and-go belt (2026-10-21)

- **`trigger.mode = "still"`**: the picture is taken only once the part has rested inside the centre band for
  `trigger.still_frames` frames (default 3), never while it moves or brakes. Switch in the setup area (*Camera &
  focus → Take the picture*), saved in config.json. A part that leaves the band without stopping is still captured
  (in motion), counted, and the operator screen shows a notice. `pass` (default) is unchanged.
- Reason: real test with a stop-and-go video filmed from a screen – in 98 of 200 good parts the first image was
  NOK, because "pass" fires on the frame in which the part arrives (motion blur / screen ghost); the majority vote
  corrected it. On that video "still" captures all 100 parts two frames after they come to rest.
- Simulator: `camera.sim_stop_frames` (parts rest in the image centre). 3 new tests.

## 2.1.6 – belt direction for a turned camera (2026-10-21)

- Setup area → *Camera & focus* → **Belt direction in the camera image**: left ↔ right (trigger lines vertical) or
  top ↕ bottom (camera turned by 90°, trigger lines horizontal). Takes effect immediately, is saved in the config file
  the app was started with (`"trigger": {"axis": …}`, all other settings kept) and taken over by the active model's
  camera profile. Only while idle; needs the setup PIN. The trigger itself already supported both directions
  (`trigger.axis`), only the switch was missing. Test `test_belt_direction_can_be_switched_for_a_turned_camera`.
- `AppConfig.persist()` writes one setting back into the config file; `QCModel.save_meta()`.

## 2.1.5 – focus assistant ends with the setup area (2026-10-21)

- The focus assistant kept running for up to 10 minutes after the setup area was left ("← Operator view · lock")
  or its PIN session timed out. The operator screen has no button to switch it off, so its box stayed in the live
  image instead of the normal trigger lines. It now switches off as soon as no device has the setup area open
  (locked or timed out). Test `test_focus_assistant_ends_with_the_setup_area` (fails on 2.1.4).

## 2.1.4 – part detection next to rails, UI theme (2026-10-20)

- **Part detection ignores structures at the image border.** Bright guide rails along the belt (or any bright or dark
  structure that runs out of the image) made the automatic polarity take the dark belt for the part: it touched the
  image border, was never "complete", the trigger never fired (teach-in only with "Capture now") and a model taught
  that way rated every part NOK. Now the polarity is the one in which a large object lies completely inside the
  image, and the part is the largest such object; the old border rule remains the fallback for parts entering or
  leaving the image. Such an object must also differ from its surroundings by at least
  `localization.min_part_contrast` grey levels (default 25), so belt texture or noise on an empty belt never counts
  as a part. Tested with a conveyor video (rails top and bottom): before 0 of 20 teach-in parts and 0 of 100
  test parts captured, now 20/20 and 100/100 (also with `trigger.detect_width` 240 as on the Pi). New test
  `test_rails_at_the_image_border_are_not_the_part`. The synthetic evaluation is unchanged (identical table).
- **UI theme "measuring table"**: graphite machine bar with a safety-yellow edge, faint measuring grid, viewfinder
  corners around the camera image, monospace for labels and numbers. OK/NOK as solid colour blocks with white text
  (readable from a distance); NOK is also striped, so it differs from OK not only by colour. Light and dark scheme,
  system fonts only (offline, CSP unchanged). Screenshots in `docs/` updated.

## 2.1.3 – CI, faster tests, code clean-up (2026-10-14)

No change to the inspection: the synthetic evaluation (`qc evaluate --synthetic`, 4 scenarios × 15 configurations)
gives exactly the same table as 2.1.2.

- **Continuous integration** (`.github/workflows/ci.yml`): `ruff format --check`, `ruff check`, `mypy` and
  `pytest --cov` on Python 3.11 (Raspberry Pi OS Bookworm) and 3.13 (Trixie) for every pull request and every push
  to `main`.
- **Tests 3.5× faster** (158 s → ~45 s on 4 cores): they run in parallel (`pytest-xdist`, one thread per worker –
  NumPy/OpenCV threads on top of the workers made a parallel run slower than a serial one), and the simulator reuses
  8 pre-generated sensor noise frames instead of drawing new random numbers for every frame (33 → 11 ms per frame;
  this also lowers the CPU load of the simulator in the web UI). Training and test data (`synthetic.compose`) are
  unchanged.
- **Test coverage 91 % → 94 %** (77 tests): all image representations, `qc evaluate` with own photo folders and CSV
  output, the Pi camera with focus motor (Camera Module 3) against the picamera2 stand-in, the camera sources from
  the config, the operator endpoints (live image, PIN state, result images, feedback).
- **`qc/improvement.py`**: the continuous-improvement logic (operator decisions, background update, release, undo,
  accepted parts, notices) moved out of `QCSystem` into its own component `ModelImprovement`, like `CameraSetup`
  (`system.py` 791 → 638 lines). The setup API calls `system.improve.…`.
- **Type check with current libraries:** `mypy` reported 17 errors against the type information of NumPy 2.5 and
  OpenCV 5 (earlier runs had not seen it). Fixed with annotations; `read_image()` gives a clear error for an
  unreadable image in `qc evaluate` instead of failing later.
- Test fix: `test_operator_acceptance_updates_the_model_during_inspection` failed about once in 10 runs – a part
  that was already being inspected with version 1 when version 2 was released is correctly logged as version 1;
  the test now waits for the first part of version 2.

## 2.1.2 – Raspberry Pi OS Trixie (2026-10-12)

- `deploy/install.sh`: no fixed `numpy<2` any more. On Raspberry Pi OS Trixie (Debian 13, Python 3.13) `picamera2`
  is built for NumPy 2 and NumPy 1.x does not exist for Python 3.13 – pip failed with *Could not find a version that
  satisfies the requirement numpy<2*. The installer now pins the NumPy version of the system (`numpy==<system>`,
  Bookworm 1.x, Trixie 2.x), so pip only picks OpenCV/SciPy versions that fit it. A NumPy inside `.venv` that hides
  the system NumPy is removed; the final check compares the major version with the system's.
- `pyproject.toml`: plain `numpy>=1.24` (the ARM marker `<2` was wrong for Trixie).
- Tested: failure reproduced with Python 3.13 + system NumPy 2.2.4 (as on the Pi); fixed installer on the same
  state → NumPy 2.2.4 kept, OpenCV, SciPy, Flask, waitress installed, `qc` registered, `config.json` valid.

## 2.1.1 – installation without sudo (2026-10-12)

- `deploy/install.sh`: without sudo, missing packages (OpenCV, SciPy, Flask, waitress) are installed into `.venv`
  with pip – ready-made packages only (no compiling on the Pi) and NumPy < 2, because `picamera2` from apt is built
  for NumPy 1.x. Clear messages for a missing `picamera2` or `python3-venv`; final check imports the modules the
  program really uses. New option `--no-camera` (laptop/simulator). Registers the command `qc` (`pip install -e .`).
  Can be run again at any time (also after an update).
- `pyproject.toml`: NumPy < 2 on ARM Linux (Raspberry Pi) via environment markers, so `pip install -e .` is safe there.
- `docs/INSTALL.de.md`: step-by-step installation guide (German).
- Tested: installer with Python 3.11 + system NumPy 1.24 without sudo (→ NumPy 1.26, OpenCV 4.11), second run,
  missing `picamera2`, laptop mode; all 72 tests pass on Python 3.11 + NumPy 1.26 + OpenCV 4.11 as on the Pi.

## 2.1.0 – continuous improvement (2026-10-12)

Requirement of the supervising professor: the model must improve during operation. Implemented as controlled
learning from the operator's decisions (human in the loop), not as unsupervised self-learning.

### Added
- Operator screen: *Within our tolerance – accept as OK* on a NOK result; the part waits for the next model update.
  *Part is actually DEFECTIVE* (and confirmed NOK results) become test parts for the release check.
- `qc/learning.py`: model update after `learning.update_after` accepted parts (default 5) or by button, trained in
  the background while the inspection continues; release check (every known defective part must still be detected);
  version number + history; *Undo last update* (swap, can itself be undone); accepted parts can be viewed and
  discarded in the setup area.
- Local tolerances instead of global thresholds (`methods.py`): accepted hole deviations widen only that hole's
  tolerance (deviation + k·σ); grey-value and ML deviations become tolerance maps only where the accepted part was
  conspicuous. Nominal geometry, mean image and thresholds are learned from the normal good parts only.
  Test: offset 8–9 px at the accepted hole 100 % → 0 % NOK; 18 px, other hole, scratches and good parts unchanged.
- Model version in the inspection and feedback logs; the batch summary compares the versions (false alarm rate).
- 11 tests (`tests/test_learning.py`); 72 tests in total, 91 % coverage; ruff 0 findings, mypy 0 errors,
  no function above complexity 15.

### Unchanged
- Without accepted parts the inspection is identical to 2.0.0 (golden master, 250 parts: 0 differences).
- Models of 2.0 load (no learned tolerances).

## 2.0.0 – core version (2026-10-08)

Goal: "as compact as possible, but as robust and accurate as possible". The inspection itself is unchanged –
verified with a golden-master comparison of 250 synthetic parts (4 part types, front and backlight): identical
OK/NOK decisions, defect types and reference screening; scores differ by at most 1·10⁻⁶ (floating-point noise
of the parallel matrix maths – version 1 differs from itself by the same amount between two runs).

### Removed (not needed for the task – KISS/YAGNI)
- Dual light (backlight + front light per part), incl. light switching
- Self-learning during operation (collected parts, background training, safety checks, undo)
- Reference part self-test
- GPIO outputs (reject, lamps) – handling of NOK parts comes later
- Checkerboard calibration → replaced by one scale value `camera.mm_per_px`
- Retraining with other methods from the UI (use `qc evaluate` to compare methods)

### Structure
- `QCSystem` (700 lines + 3 mixins sharing ~105 attributes) → coordinator plus components with one
  responsibility each: `CameraSetup`, `TeachIn`, `inspect_part`/`vote`, `ResultStore`, `DriftMonitor`
- `Recipe` merged into `QCModel` (sensitivity and camera profile are stored with the model)
- Web UI: 370-line `create_app` → package `qc/web` with two Flask blueprints (operator / setup) and `auth.py`
- `QCModel.train` split into prepare → screen → report (`FitResult` instead of temporary attributes)
- `GeometryMethod.fit/score` split into named steps
- Command line moved to `qc/cli.py`; `main.py` stays as entry point (autostart unchanged)
- Inspection runs outside the lock → the web UI no longer waits for an inspection on the Pi 3

### Security
- CSRF protection: modifying requests need the `X-QC-Client` header
- PIN brute-force lockout per device instead of global (no lock-out of the technician)
- Security headers (CSP, X-Frame-Options, nosniff, Referrer-Policy, no-store for the API)
- Training report and all setup functions require the setup PIN

### Robustness
- Parts that could not be inspected (Pi overloaded) are logged as `NOT_INSPECTED` and counted in the batch summary
- `config.json` and single-light models of version 1 still load; removed config sections are reported, not fatal

### Code standards
- `pyproject.toml` (PEP 621) with pytest, coverage, ruff and mypy configuration
- PEP 8 formatting (ruff format), 0 lint findings, 0 mypy errors, cyclomatic complexity ≤ 15 everywhere
- 61 tests (was 67, of which 16 covered removed features), 90 % coverage

| Metric | 1.x | 2.0 |
|---|---|---|
| Python statements | 4 603 | 3 607 (−22 %) |
| Lint findings (same rule set) | 330 | 0 |
| mypy errors | 353 | 0 |
| Functions rated D/E/F (radon) | 9 | 0 |
| Largest function | 369 lines | 77 lines |
| Test coverage | – | 90 % |

## 1.x – full version
Reference screening (leave-one-out) added; see README, section "Reference screening".
