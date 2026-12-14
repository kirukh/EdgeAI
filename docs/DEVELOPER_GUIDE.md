# Developer guide – how the project is built and how it got here

For the next student who continues this project. Read this after the [README](../README.md) (what the system does)
and the [installation guide](INSTALL.md) (how to get it running). This guide explains **how the code is organised,
why it looks the way it does, and how to change it safely**.

**Status:** version 2.10.2, paused in December 2026. All tests pass (151 tests, 93 % coverage), `ruff` and
`mypy --strict` report no findings. Everything was developed and tested with the built-in simulator and synthetic
parts; the Raspberry Pi set-ups (Pi 3 + Camera Module v2, Pi 5 + Logitech C310) were used for the camera code and
timing. **The accuracy on real parts at a real conveyor still has to be measured** – that is the most important open
task (see [Open tasks](#9-open-tasks-and-ideas)).

Contents:
1. [The task](#1-the-task)
2. [How the project developed](#2-how-the-project-developed)
3. [The big picture](#3-the-big-picture)
4. [Runtime: threads, modes, locking](#4-runtime-threads-modes-locking)
5. [Module map](#5-module-map)
6. [Key ideas you need to understand the code](#6-key-ideas-you-need-to-understand-the-code)
7. [Files and data on disk](#7-files-and-data-on-disk)
8. [Development workflow](#8-development-workflow)
9. [Open tasks and ideas](#9-open-tasks-and-ideas)

---

## 1. The task

Camera-based OK/NOK inspection of flat metal parts (plates with holes, cut-outs, milled and deburred edges) on a
conveyor belt, running on a Raspberry Pi. Constraints that shaped every design decision:

- **Only good parts for teaching.** In a real factory there are no collections of defective parts, and new defects
  appear that nobody has seen before. Every method therefore learns "what good looks like and how much it varies"
  and flags anything outside that – *unsupervised* / *one-class* learning.
- **Small computer.** A Raspberry Pi 3 had to work, so no deep learning, no GPU: classical image processing
  (OpenCV), statistics (NumPy/SciPy) and a light machine-learning method (PCA).
- **Operated by non-experts.** A simple operator screen (big OK/NOK, plain-language defect names) and a separate
  PIN-protected setup area for the technician.
- **Explainable.** Each NOK names the defect and marks it in the picture; every measured value can be checked
  against its tolerance in the part detail view.
- **Improves in operation** (requirement of the supervising professor, version 2.1): the model learns from the
  operator's decisions – controlled, with a release check and undo, never by itself.

---

## 2. How the project developed

The full history with all details and measurements is in the [CHANGELOG](../CHANGELOG.md). In short:

| Version | Date (2026) | What happened | Lesson / reason |
|---|---|---|---|
| **1.x** | until Oct | "Full version": dual light (front + backlight), self-learning, GPIO outputs, checkerboard calibration, reference self-test. Grew to 4 600 statements, 330 lint findings, functions of 369 lines. | Many features, hard to maintain and to verify. |
| **2.0** | 8 Oct | **Core version**: everything the task did not need was removed (KISS/YAGNI); `QCSystem` (700 lines + 3 mixins) split into small components; web UI split into blueprints; security (CSRF header, PIN lock-out per device). Inspection results proven **identical** with a golden-master comparison of 250 parts. | Refactor only with a golden master: same input → same output, checked automatically. |
| 2.1 | 12 Oct | **Continuous improvement**: *accept as OK* / *actually defective*, background update, release check, versions, undo. Install script works without sudo; Raspberry Pi OS Trixie (NumPy 2). | Learning must be *local* (only where the part deviated) – a global threshold change made the model blind for scratches. |
| 2.1.x | Oct | Part detection next to rails, belt direction for a turned camera, capture mode *still* for stop-and-go belts, CI, faster tests. | Real set-ups differ from the simulator in many small ways. |
| 2.2 | 23 Oct | **Code quality**: `methods.py` → package `qc/methods/`, `ModelStore`, `mypy --strict` from 300 findings to 0, 213 docstrings. Again a golden master (428 parts). | |
| 2.3 | Nov | **Raspberry Pi 5 + USB camera** (Logitech C310): newest-frame grabber, `v4l2-ctl` controls, MJPG/YUYV. | USB cameras queue old frames and have their own automatic modes that must be switched off. |
| 2.4 | 16 Nov | **Edge inspection** (`edge`: corner radius, roughness, chamfer), free working resolution (640–1280 px), averaging of several frames at standstill. | Defects on milled parts sit *on* the edge, where image comparison is blind. |
| 2.5 | 20 Nov | LCD piece counter (Grove-LCD RGB); all texts in English. | |
| 2.6 | 30 Nov | **Accuracy before speed**: camera calibration (lens distortion, flat field, mm scale), uncompressed full-resolution images. | A cheap lens bends lines: 0.8 px position scatter without correction, 0.01 px with it. |
| 2.7 | 30 Nov | Exact edges and holes under uneven real light (local shading correction, hole edges relative to their own surroundings, wider chamfer band). | Every change kept only where it measurably helps. |
| 2.8–2.10 | 1 Dec | **Parts database** (SQLite), parts overview, detail view with every measured value, *unsure* results, defects marked by hand, charts. | Traceability: every part can be looked up later. |
| (lab) | Dec | **Tuning Lab**: per-part settings (recipes) in the setup area, live FPS control, experiment log. | Real parts need per-part tuning that the simulator never showed. |
| **2.10.2** | 14 Dec | **Clean-up before the pause**: bugs fixed, dead code removed, Tuning Lab logic moved into `qc/tuning.py`, PEP 8/257 applied everywhere, documentation rewritten. | |

---

## 3. The big picture

```
            ┌─────────────── Raspberry Pi ────────────────────────────────────────────┐
 camera ──► │ camera.py / usb_camera.py  →  calibration.py (undistort, flat field)    │
            │        ↓ every frame                                                   │
            │ trigger.py: is a whole part in the centre?  → 3 shots of the part      │
            │        ↓ queue (max. 3 parts)                                          │
            │ inspection.py: per shot → model.py: QCModel.inspect                    │
            │   alignment.py   find the part, rotate/shift it onto a fixed canvas,   │
            │                  normalise brightness (background 0, part 1)           │
            │   methods/       geometry · edge · diff · pca  → score per method      │
            │   model.py       fusion decision × sensitivity → OK / NOK + defects    │
            │   inspection.py  majority vote of the shots                            │
            │        ↓                                                               │
            │ results.py (history, CSV) · database.py (SQLite) · drift.py · lcd.py   │
            │ improvement.py / learning.py: operator feedback → new model version    │
            │        ↕                                                               │
            │ system.py (QCSystem): coordinates everything, owns the operating mode  │
            │        ↕                                                               │
            │ web/ (Flask + waitress): operator screen, setup area, parts overview   │ ──► browser
            └─────────────────────────────────────────────────────────────────────────┘
```

**Teaching** (`teach.py` → `model.py: QCModel.train`): the good parts are aligned to the first one, every method
`fit`s its statistics, a leave-one-out check removes a defective part that was taught in by mistake
(*reference screening*), and the result is saved as a model folder.

**Without a camera** the same code runs with `SimulatorSource` (synthetic conveyor from `synthetic.py`) or
`FolderSource` (images from a folder) – that is how all tests and most development work run.

---

## 4. Runtime: threads, modes, locking

`QCSystem` (`qc/system.py`) is the only object the web UI talks to. It runs these threads:

| Thread | Code | Does |
|---|---|---|
| `qc-camera` | `QCSystem._camera_loop` | reads frames, updates the live image, runs the trigger, puts the shots of a part into the queue |
| `qc-inspect` | `QCSystem._worker` | takes parts from the queue and inspects them **outside the lock**, so the UI never waits |
| training / camera setup | `_train`, `_run_camera_setup` | started on demand, run in the background |
| model update | `improvement.py` | retrains a new version from accepted parts while the inspection continues |
| `qc-usb-camera` | `usb_camera.py` | USB cameras only: reads all the time and keeps only the newest frame |
| `qc-lcd` | `lcd.py` | writes the display; I²C errors never reach the inspection |
| web server | waitress | one thread per HTTP request |

**Operating mode** (`QCSystem.mode`): `idle`, `camera_setup`, `calibrating`, `learning`, `training`,
`inspecting`. Most settings may only change in `idle` – methods call `_require_idle()` and raise a `ValueError`
otherwise, which the web layer turns into a readable error message.

**Locks:** `QCSystem.lock` protects the mode and the components; `_camera_lock` protects the camera object
(`read()` vs. a camera restart). Rule: never inspect or train while holding `lock` – copy what you need, release
the lock, then compute.

**Errors:** user errors are `ValueError` (→ HTTP 400 with the message) and `ConfigError` (→ clear start-up
message). Every message the user sees is plain English and says what to do.

---

## 5. Module map

| Layer | Module | Responsibility |
|---|---|---|
| Entry | `main.py`, `qc/cli.py` | command line: `qc web`, `train`, `inspect`, `benchmark`, `generate`, `evaluate`, `archive`, `lcd-test` |
| Configuration | `qc/config.py` | all settings as dataclasses (`AppConfig` with one section per dataclass), `load`, `validate`, `persist` |
| Camera | `qc/camera.py`, `qc/usb_camera.py`, `qc/calibration.py` | Pi camera, USB camera, image folder, simulator; frame correction |
| Camera set-up | `qc/camera_setup.py`, `qc/autosetup.py` | automatic exposure/zoom/focus (pure calculations in `autosetup.py`) |
| Part detection | `qc/trigger.py` | one capture per passing or resting part |
| Image processing | `qc/alignment.py`, `qc/representations.py` | localisation, alignment, normalisation; image representations (gray, edges, CLAHE, …) |
| Inspection | `qc/methods/` (`base`, `geometry`, `edge`, `diff`, `pca`) | the four inspection methods, each with `fit` / `score` / `state` / `load_state` |
| Part type | `qc/model.py`, `qc/model_store.py`, `qc/teach.py` | training, inspection, fusion decision, saving; model folders; teach-in session |
| Per part | `qc/inspection.py` | several shots per part: majority vote or averaging at standstill |
| Results | `qc/results.py`, `qc/database.py`, `qc/archive.py`, `qc/charts.py`, `qc/visualize.py` | history, CSV logs, SQLite, batch ZIP, SVG charts, defect marking |
| Improvement | `qc/learning.py`, `qc/improvement.py` | accepted parts and test parts on disk; background update, release check, undo |
| Tuning | `qc/tuning.py` | Tuning Lab: validated per-part settings, retraining, experiment log |
| Monitoring | `qc/drift.py`, `qc/lcd.py` | image-quality drift; LCD display |
| Coordination | `qc/system.py` | `QCSystem`: threads, modes, all public actions |
| Web | `qc/web/` | `create_app`; blueprints `operator_api.py` (no PIN) and `setup_api.py` (PIN); `auth.py`; `static/` (plain HTML/CSS/JS, no build step) |
| Evaluation | `qc/synthetic.py`, `qc/evaluate.py` | synthetic parts with defects; comparison of method × representation |
| Deployment | `deploy/install.sh`, `deploy/run.sh` | installation and autostart on the Pi |

---

## 6. Key ideas you need to understand the code

**Canvas.** After alignment every part lies in the same pose on a fixed image (the *canvas*). All methods compare
pixel by pixel on this canvas, so they never have to care about where the part lay on the belt.

**Photometric normalisation.** Background → 0, part → 1 (`AlignedPart.norm`). Brightness changes of the lamp or the
exposure then cancel out.

**Resolution independence.** All pixel settings in `config.json` are given for 640 px working width. A method
converts them with `self.px(length)` and `self.area(pixels)` (`methods/base.py`), so a part taught at 1280 px needs
no retuning.

**Thresholds from good parts only.** Geometry tolerances are `max(minimum tolerance, k·σ)` of the good parts.
`diff` and `pca` use **leave-one-out**: each good part is scored against a model of the *other* good parts; the
threshold lies above the worst good part with a safety margin.

**Score ≥ 1 means NOK** for every method. **Fusion** (`model.py: decide`): a method decides alone only above its
stand-alone level (e.g. PCA 1.5); weaker findings need a second method to agree. **Sensitivity** multiplies the
scores per method and part type.

**Reference screening.** One defective part among the references would widen all thresholds. Each reference is
therefore checked against the others before training finishes; outliers are left out and reported (at most 25 %).

**Local tolerances (continuous improvement).** An accepted deviation widens the tolerance *only where it is* – that
hole, that image region – never the global threshold. The **release check** (`learning.py`) rejects a new version
if it would miss a part that was confirmed defective.

**Recipes (Tuning Lab).** The settings stored *in a model* (`loc_cfg`, `method_cfg`) are its recipe. Runtime
settings change at once; settings that change what was learned (image representation, decision rule) retrain the
model from its stored references as a new version (`tuning.retrain`). Saved recipes live in `config.json` under
`tuning_profiles`.

**Configuration.** `AppConfig.load` reads `config.json` over the defaults of the dataclasses, reports unknown keys
and invalid values (`validate`) and refuses to start with a clear message. `persist` writes single values back
(atomic write, then reads the file again to verify).

---

## 7. Files and data on disk

| Path | Content | In Git? |
|---|---|---|
| `config.example.json` | template with every setting and its default | yes |
| `config.json` | the settings of this installation (created by the installer) | **no** |
| `data/models/<name>/` | one taught part type: `meta.json`, `arrays.npz`, `refs/`, `pending/`, `known_bad/`, `previous/` | no |
| `data/calibration/` | lens model and flat field of the camera | no |
| `data/qc.sqlite` | database of every inspected part | no |
| `data/results/<date>/` | CSV logs and NOK images of the current batch | no |
| `data/archive/*.zip` | finished batches | no |
| `data/experiments/` | Tuning Lab experiment log per part type | no |
| `data/logs/qc.log` | log file (3 × 1 MB, rotating) | no |

---

## 8. Development workflow

### Set up

```bash
git clone https://github.com/kirukh/EdgeAI.git && cd EdgeAI
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"                                  # the package + pytest, ruff, mypy
qc web --camera sim                                      # simulator at http://localhost:8000
```

### Before every commit

```bash
ruff format .            # formats the code (PEP 8)
ruff check .             # lint: style, bugs, imports, docstrings, complexity
mypy                     # type check (strict)
pytest                   # all tests, in parallel; pytest -n 0 -k <name> for one test while debugging
```
CI (`.github/workflows/ci.yml`) runs the same on Python 3.11 (Raspberry Pi OS Bookworm) and 3.13 (Trixie) for every
pull request. Work on a branch, open a pull request into `main`, merge when CI is green.

### Code standard

| Rule | Standard / tool |
|---|---|
| Formatting, 99 characters per line | PEP 8, `ruff format` |
| Imports, naming, bug patterns, modern syntax, complexity ≤ 15 | `ruff check` (rules listed in `pyproject.toml`) |
| Docstring for every module, class and public function: one summary line, then details | PEP 257, Google convention |
| Type hints everywhere | PEP 484, `mypy --strict` |
| Comments explain **why**, not what; only where the code is not obvious | – |
| Everything in English: code, comments, messages, UI | – |
| Exceptions to a rule | `# noqa: <rule>  <reason>` on the line, or in `pyproject.toml` with a comment |

### Tests

| File | Covers |
|---|---|
| `tests/conftest.py` | helpers: synthetic shots, a simulated `QCSystem` (`make_system`), a web client |
| `test_pipeline.py`, `test_accuracy.py` | alignment and inspection end to end; measuring accuracy under uneven light, reflections, burrs, chamfers |
| `test_screening.py`, `test_learning.py` | reference screening; continuous improvement and release check |
| `test_edge.py`, `test_calibration.py` | edge method; camera calibration |
| `test_web.py`, `test_parts.py` | web API workflows; database, parts overview, charts |
| `test_tuning.py`, `test_optimization.py` | Tuning Lab; detection blur, FPS, synthetic camera effects |
| `test_features.py`, `test_lcd.py` | fusion, voting, feedback, camera set-up, security, config, camera sources (with a stand-in for `picamera2`), USB camera; LCD |

When you change the inspection itself, compare before and after: `qc evaluate --synthetic --md before.md`, change
the code, `qc evaluate --synthetic --md after.md`, compare the tables. A refactoring must give identical results.

### Common changes – where to touch

| You want to … | Change |
|---|---|
| add a setting | a field in the dataclass in `config.py` (with a comment), a check in `validate`, the entry in `config.example.json`, the README if users need it |
| add an inspection method | a class derived from `Method` in `qc/methods/`, register it in `METHODS` (`methods/__init__.py`), defect labels in `base.py`, a stand-alone level (`MethodConfig`, `standalone_levels` in `model.py`), tests |
| add an image representation | a function and an entry in `REPRESENTATIONS` (`representations.py`) – the UI, the evaluation and the Tuning Lab pick it up |
| add a web action | a method on `QCSystem` (logic), a route in `operator_api.py` (operator) or `setup_api.py` (needs the PIN), the button in `static/` |
| add a command | a `cmd_…` function and a sub-parser in `cli.py` |
| try an idea on data | `qc generate` (synthetic images, also with `--motion-blur`, `--defocus`, `--glare`), `qc evaluate`, `qc benchmark` |

### On the Raspberry Pi

Develop on the laptop with the simulator; copy to the Pi only for camera, timing and real-part tests
(`git pull` on the Pi, `sudo systemctl restart qc`). Measure the time per part with `qc benchmark` on the Pi itself.

---

## 9. Open tasks and ideas

The most important ones in short – the full list with effort estimates, technical debt and thesis topics is in the
[outlook](OUTLOOK.md).

1. **Measure the accuracy on real parts** (most important). Collect labelled photos (`test/ok`, `test/nok/<defect>`)
   from the real set-up, including borderline defects, and run `qc evaluate --train <good> --test <test>`. The 100 %
   detection rates in the README are synthetic and only show that the pipeline works.
2. **Tune the per-part recipes** with the Tuning Lab on real parts and record each run in the experiment log.
3. **Reject output:** GPIO outputs (reject flap, signal lamp) were removed in 2.0 – a real line needs them again.
4. **Security for production:** user accounts and HTTPS (reverse proxy); today the operator level has no login.
5. **Speed on the Pi 3:** most time is spent in the alignment; `localization.rotation_search: "flip"` is the big
   lever when parts arrive roughly oriented.
6. **Parts that can lie on either side** need one model per side today; an automatic side detection would help.
