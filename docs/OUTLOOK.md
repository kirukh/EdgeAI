# Outlook – where the project can go next

This document collects what can be improved and extended after version 2.10.2 (paused in December 2026). It is meant
for the next student or team who continues the work. It is a list of options, not a fixed plan. Pick what fits the
goal of your project phase.

Read the [developer guide](DEVELOPER_GUIDE.md) first. It explains how the code is organised and where to make
changes.

Effort is a rough estimate for one student who already knows the project:
**S** = a few days, **M** = 1–3 weeks, **L** = a month or more.

---

## 1. Where the project stands

| Area | Status |
|---|---|
| Inspection pipeline | Complete: localisation, alignment, four methods (geometry, edge, diff, PCA), fusion decision, majority vote, reference screening. |
| Operation | Operator screen, setup area with PIN, teach-in assistant, automatic camera setup, calibration, Tuning Lab, parts database, charts, batch archives, LCD. |
| Continuous improvement | Operator decisions → background update with release check, versions and undo. |
| Code quality | 151 tests (93 % coverage), `ruff` and `mypy --strict` without findings, CI on Python 3.11 and 3.13. |
| **Not yet done** | **Measuring the accuracy on real parts at a real conveyor.** All detection rates so far come from synthetic parts. |

The most valuable next step is therefore not a new feature but **evidence**: how well does the system work on the
real parts, and why does it fail when it fails?

---

## 2. Priority 1 – validate on real parts

Without this, every other improvement is guesswork.

| # | Task | Effort | Result |
|---|---|---|---|
| 2.1 | **Build a labelled image set** from the real set-up: 15–30 good parts for teaching, plus test parts sorted as `test/ok` and `test/nok/<defect type>`. Include *borderline* defects (slightly shifted hole, small burr, fine scratch), not only obvious ones. | M | A dataset that stays useful for every later change. |
| 2.2 | **Measure** with `qc evaluate --train <good> --test <test> --md result.md`: detection rate per defect type, false-alarm rate, time per part. | S | The first honest numbers for the README and a report. |
| 2.3 | **Analyse the errors**: for every missed defect and every false alarm, look at the detail view and find the cause (light, alignment, tolerance, method). Tune the part's recipe in the Tuning Lab and record every run in its experiment log. | M | A list of the real weak points, which decides what to work on next. |
| 2.4 | **Repeatability**: run the same part through 20 times. The same part must always get the same result, and its measured values should scatter only a little. | S | The measuring uncertainty of the system, needed for any tolerance in mm. |
| 2.5 | **Compare with a reference measurement** (calliper, measuring microscope) for hole positions and diameters in mm. | M | Shows whether the calibration and the mm values are correct. |

An established way to report 2.4/2.5 is a **measurement system analysis** (gauge R&R, as in VDA 5 or MSA): it says
whether the system is fit for a given tolerance.

---

## 3. Priority 2 – ready for a real production line

| # | Task | Effort | Why |
|---|---|---|---|
| 3.1 | **Reject output**: a GPIO signal or relay for a reject flap or a signal lamp (removed in 2.0, see CHANGELOG). Use a separate module (e.g. `qc/outputs.py`) that `QCSystem` calls after each result, with a test mode. | M | Today the result is only shown – nothing removes a NOK part from the belt. |
| 3.2 | **Hardware trigger**: a light barrier on a GPIO input instead of the image-based trigger. | M | More reliable at higher belt speeds, less CPU per frame. |
| 3.3 | **Lighting**: a fixed enclosure with diffuse LED light (dome or ring light) and, for holes, a backlight. The software already supports `front` and `back` lighting in the simulator and the evaluation. | M | Light causes more problems than any algorithm, so constant light is the cheapest gain in accuracy. |
| 3.4 | **Security for a shared network**: user accounts with roles (operator / technician), HTTPS via a reverse proxy (e.g. Caddy or nginx), log of who changed what. | M | Today the operator level has no login and the server speaks plain HTTP (see README, *Security*). |
| 3.5 | **Long-run test**: let the system run for several days (simulator or real belt) and watch memory, disk space (`data/`), log rotation and the database size. Add a clean-up of old results. | S–M | Problems that only show up after days, not in the tests. |
| 3.6 | **Backup and restore** of `data/models`, the calibration and `config.json` (e.g. one button that writes a ZIP). | S | Moving to a new Pi or SD card without teaching everything in again. |
| 3.7 | **Speed on a Pi 3**: most of the time is spent in the alignment. Measure with `qc benchmark`; `localization.rotation_search: "flip"` is the big lever when parts arrive roughly oriented. | S | Higher belt speed without new hardware. |

---

## 4. Priority 3 – better inspection

| # | Idea | Effort | Notes |
|---|---|---|---|
| 4.1 | **Modern anomaly detection** as a fifth method: *PaDiM* or *PatchCore* (features of a small pre-trained CNN, compared with the good parts). Like PCA, it needs only good parts. | L | Usually clearly better than PCA on surfaces. Too slow for a Pi 3; feasible on a **Pi 5**, especially with the **Raspberry Pi AI HAT+ / AI Kit** (Hailo accelerator) or an ONNX model. The `Method` interface (`fit`, `score`, `state`) is made for such an addition. |
| 4.2 | **Measure against the drawing**: import nominal holes and outline from a DXF/CAD file instead of learning them only from good parts. | L | Real tolerances from the drawing (`pos_tol_mm`, `dia_tol_mm` already exist as global values). |
| 4.3 | **Both sides of a part**: detect automatically which side faces up and pick the matching model (today: one model per side). | M | Fewer models, no wrong-side false alarms. |
| 4.4 | **Defect classification**: the defects marked by hand (since 2.8) could train a small classifier that names the defect type more precisely. | M | Uses data the system already collects. |
| 4.5 | **Higher resolution where needed**: a second, zoomed camera or a high-resolution crop only around the holes. | M–L | Finer measurement without slowing down the whole image. |
| 4.6 | **3D / height**: blind holes, chamfer depth and bent parts are only seen indirectly in 2D. Options: structured light, a laser line, or a stereo camera. | L | A research topic in itself. |
| 4.7 | **Better synthetic data**: make the simulator closer to reality (real textures, reflections, measured lens distortion), or generate defects on real photos. | M | Faster development without the belt; tests with realistic difficulty. |

---

## 5. Priority 4 – operation and data

| # | Idea | Effort | Notes |
|---|---|---|---|
| 5.1 | **Statistical process control (SPC)**: control charts of hole positions and diameters over time, warning before parts go out of tolerance (trend, not only OK/NOK). | M | The data is already in the database and the detail view (`qc/database.py`, `qc/charts.py`). |
| 5.2 | **Connection to factory systems**: send results via MQTT or OPC UA, or offer a REST/JSON export for an MES. | M | Makes the station part of a production line instead of an island. |
| 5.3 | **Several stations**: a central page that shows all Pis, their counters and models; copy a model from one station to another. | L | Only worth it with more than one station. |
| 5.4 | **Remote maintenance**: update and restart from the web page; health status (temperature, CPU, disk). | M | Less work at the machine itself. |
| 5.5 | **Languages**: the UI texts are in English and spread over HTML/JS/Python. Collecting them in one place would allow a German or other version. | M | Only if operators need it. |

---

## 6. Technical debt – worth fixing on the way

Small things that were noticed during the clean-up and left as they were:

| # | Item | Effort |
|---|---|---|
| 6.1 | `qc/system.py` (≈ 1 180 lines) is the largest module. Calibration, archive/parts access and the Tuning Lab methods could move into their own small components, as was done before with `CameraSetup` and `ModelImprovement`. | M |
| 6.2 | **No tests for the JavaScript** of the web UI. A few Playwright browser tests (teach-in, inspect, parts overview, Tuning Lab) would catch broken buttons. Playwright is already used for the screenshots. | M |
| 6.3 | The **Tuning Lab page** is built as an HTML string inside `setup.js`. It would be clearer as normal HTML in `index.html`, like the other tabs. | S |
| 6.4 | The **detection blur** offers different choices in three places: CLI `0, 3–9`, UI `0, 3–11`, config `0` or odd `3–31`. One list in `qc/config.py`, used by all three, would avoid confusion. | S |
| 6.5 | The **detail view** of a part: the edge table is wider than its column on smaller screens (CSS). | S |
| 6.6 | Settings that are new in a version are not added to an existing `config.json`. A small `qc config --upgrade` command could add the missing entries with their defaults. | S |
| 6.7 | **Dependency updates**: check OpenCV, NumPy and Flask once per semester against both Raspberry Pi OS versions (CI already tests Python 3.11 and 3.13). | S |

---

## 7. Topics for theses or student projects

Each of these is large enough for a project or thesis of its own and builds on the existing code:

- **Accuracy study:** a systematic evaluation on real parts, a measurement system analysis and a comparison with
  manual inspection (2.1–2.5).
- **Classical vs. deep learning:** add PaDiM/PatchCore (4.1) and compare it with the four existing methods in
  accuracy, speed on the Pi and explainability.
- **Learning in operation:** how many operator decisions does the model need, and how safe is the release check?
  Simulation with the existing continuous-improvement code.
- **Line integration:** reject output, light barrier and MES connection (3.1, 3.2, 5.2) on a demonstrator belt.
- **CAD-based inspection:** nominal geometry from the drawing instead of from good parts (4.2).

---

## 8. Suggested order

If there is no other goal, this order gives the most benefit for the effort:

1. Real image set and measurement (2.1–2.3), so the project's weak points become known.
2. Lighting enclosure (3.3) and repeatability (2.4).
3. Fix what the measurement shows to be weakest: tuning, light, or a better method (4.1).
4. Reject output and hardware trigger (3.1, 3.2): the step from demonstrator to production station.
5. SPC and line connection (5.1, 5.2).

Keep the habits that kept the code in good shape: one branch per change, tests for every new feature, `ruff` /
`mypy` / `pytest` green before every merge, and a CHANGELOG entry with measured numbers.
