# Changelog

## 2.3.0 – detection logic for live operation (2026-12-09)

Phase 2 of the optimisation (log: `docs/image_optimization_experiments.md`, report:
`docs/image_optimization_final.md`, section "Phase 2"). Applies to part types taught in with this version –
**teach existing part types in again** to use it; models saved before keep their behaviour.

- IMG-017 scale compensation: a camera that is 1 % closer/further away (or a slightly higher part) no longer makes
  every good part NOK. The fine alignment measures the part size and compensates up to ±4 %
  (`localization.max_scale_change`); a part outside ±2 % (`method.size_tol_ratio`) is NOK with the new defect
  `PART_SIZE` ("Part too big / too small (or camera moved)"). Drift warning for the part area now at ±2 %
  (`drift.area_tol`, ≈ 1 % linear), so it comes before parts are rejected.
- IMG-018b thin scratches: the reference comparison no longer deletes 1–2 px wide deviations inside the material
  (`method.diff_cleanup` = "lines"; at the edges the 3 × 3 opening stays). Scratches at 75 % of the nominal contrast:
  19 % → 96 % detected.
- Hold-out confirmation: FN 524 → 468 (56 better, 0 worse), false alarms 0 → 0; front-light surface defects missed
  148 (2.1) → 124 (2.2) → 68. ≈ +0.3 ms per part.
- Evaluation: robustness runs with scale 97–103 %, detection curve for the part size. 8 new tests (82 in total).

## 2.2.0 – image optimisation (2026-12-09)

Systematic, experiment-by-experiment optimisation of the image pre-processing (plan:
`docs/image_optimization_plan.md`, log: `docs/image_optimization_experiments.md`, report:
`docs/image_optimization_final.md`). 18 experiments, 2 kept:

- IMG-001: smoothing before the reference comparison 5 × 5 → 3 × 3 (`method.diff_blur` default 3).
- IMG-008: new representation `sharp` (unsharp mask inside the material, edges untouched) as default
  `method.diff_representation` for new models. Saved models keep their stored settings and inspect as before.
- Final test (hold-out data, run once): FN 548 → 524, 24 images better, 0 worse, false alarms 0 → 0;
  ≈ +0.5 ms per part.
- New `tools/img_eval.py` (reproducible evaluation, robustness, detection limits, teach-in check, stage timing);
  `qc evaluate` grid includes `diff[sharp]`. 2 new tests (74 in total).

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
