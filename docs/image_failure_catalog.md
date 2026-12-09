# Image failure catalogue

Known failure modes of the inspection, their suspected/confirmed cause and what was tried.
Experiments: [`image_optimization_experiments.md`](image_optimization_experiments.md).

## FAIL-001 – Thin scratches missed under front light

* **Problem.** Baseline: 228 of 450 front-light scratches missed across all conditions (nominal 3–9 of 30 per
  scenario; "subtle" half-contrast scratches: all). Diff scores of missed scratches 0.6–0.97 (close misses), subtle
  exactly 0.
* **Cause (confirmed by diagnosis).**
  1. The learned per-pixel spread of the diff method is at its floor (`diff_sigma_floor` 0.04) on 98 % of the
     part → the z-threshold acts as an absolute threshold of 0.24; smoothing only lowers the scratch peak.
  2. The 3 × 3 morphological opening after thresholding (`DiffMethod._clean`) removes regions thinner than 3 px:
     missed scratches have 100–230 px above the threshold, 0–30 px after the opening.
  3. Bilinear resampling in the alignment weakens thin lines a little.
* **Tried.** IMG-001 smoothing 5 → 3: KEEP (−22 FN). IMG-002 bicubic warp: REJECT (−7, +11 % time). IMG-004 no
  smoothing: REJECT (mixed; regions too thin for the opening). IMG-003/005 PCA resolution / edge pre-blur: REJECT.
  IMG-006 CLAHE: REJECT (+237 FN). IMG-007 unsharp mask: −36 FN but a teach-in side effect (FAIL-005) →
  INVESTIGATE; IMG-008 interior-only sharpening: KEEP (−33 FN). Front-light scratch FN 228 → 174.
* **Phase 2 (released by the user).** Cause 2 solved by IMG-018b: line cleanup inside the material, 3 × 3 opening
  kept at the edges (IMG-018 without that restriction: 20 false alarms from 1 px edge lines). Dev FN 784 → 709,
  0 worse; front-light surface defects under every robustness perturbation detected except bright +20 %
  (clipping, FAIL-007: 42 → 12); scratch detection at 0.75 × contrast 19 → 96 %. Open: scratches below half the
  nominal contrast (z-threshold / sigma floor – not changed: would raise the false-alarm risk on real surfaces
  without real images to check it).

## FAIL-002 – Surface defects under backlight

* **Problem.** Scratches and stains under backlight: 100 % missed (600 FN of the baseline's 839).
* **Cause.** Backlight shows the silhouette; surface contrast in the simulation ≈ 9 grey levels on a dark part.
  Physical limit of the lighting, not of the image processing.
* **Decision.** Not a pre-processing target. Monitored for regressions. Recommendation: surface defects need front
  light (plan step 14, lighting) – or a second, front-lit image.

## FAIL-003 – Subtle stains

* **Problem.** "subtle" stains (60 % size) under front light: 2–3 of 30 missed per scenario.
* **Status.** Low priority; unchanged by IMG-001..007.

## FAIL-004 – A good reference excluded in a clean teach-in (pre-existing)

* **Problem.** In 2 of 120 clean teach-ins (seed 2014, part B, front and backlight) a good reference is excluded
  as "different in the image comparison (63 px)".
* **Status.** Present in the baseline code (identical before/after IMG-001). Teach-in logic, not pre-processing.
  Not yet analysed in depth; candidate for plan steps 25/26 (robust statistics / teach-in quality gate).
* **Analysed (ANA-005).** The excluded reference has its slot shifted by 1.8 px (3.6 σ of the generator's scatter);
  the exclusion is correct. No change.

## FAIL-005 – Sharpening turns hole-edge scatter into deviations (IMG-007)

* **Problem.** Unsharp masking of the whole image → under backlight, the normal hole-position scatter of good parts
  (±0.5 px) produces deviations at hole edges; a good reference was excluded
  (`test_clean_teach_in_excludes_nothing[B-back]` fails; 1 / 120 additional exclusions in the teach-in check).
* **Cause.** Overshoot of the sharpening at full-contrast edges (backlight edge = 0 → 1 step).
* **Resolved by IMG-008** (sharpening only ≥ 3 px away from outline and holes): teach-in check back to the
  baseline (2 / 120), the screening test passes, 33 fewer FN.

## FAIL-006 – Scale change of 1 % makes every good part NOK (pre-existing)

* **Problem.** Robustness test (plan phase 16): inspection images scaled to 99 % or 101 % (e.g. camera distance or
  part height changes by 1 %) → 599–600 of 600 good parts NOK, in the baseline and now. ±0.5 % is still fine.
* **Cause.** The alignment compensates position and rotation, not scale. At the ends of a 300 px part the outline
  moves by ≈ 1.5 px; the pixel-wise reference comparison (diff) jumps to a score of ≈ 17. Geometry is not affected.
* **Status.** Not a pre-processing topic. Options (need a decision – alignment/detection logic): estimate the scale
  in the ECC step (similarity instead of Euclidean motion) – but this would also normalise away a real "part too
  large/small" deviation, which then must be checked by geometry; or rely on the drift monitor (area tolerance
  3 %, currently too loose for this).
* **Solved in phase 2 (IMG-017).** Scale compensation in the fine alignment (only for a size change > 0.25 %, up to
  ±4 %) + explicit size check `PART_SIZE` (±2 %) + drift area tolerance 2 %. Scale 99/101 %: 600 → 0 false
  alarms; ±3 % is rejected on purpose with the message "part larger/smaller (or camera moved)".

## FAIL-007 – Brighter lighting (+20 %) hides bright scratches

* **Problem.** +20 % brightness at inspection: front-light surface FN 42 (nominal 12); baseline 58 (24).
* **Cause.** Bright scratches (part ≈ 180 + 60 grey levels) clip at 255 – information is lost in the camera.
* **Status.** Exposure topic (plan phase 1/04, automatic camera setup targets level 225). Needs the camera.
* **Phase 2.** With IMG-018b only 12 (before 42) front-light surface defects are lost at +20 %; the contrast drift
  warning fires at this brightness (test added).

## FAIL-008 – Position offsets below the tolerance are partly reported

* **Observation.** Detection limits (plan phase 17): hole offsets of 3–4 px are rated NOK in 67–98 % of the parts
  although the minimum position tolerance is 6 px – the diff method sees the shifted hole edge. Baseline and final
  alike (2 px 17 → 16 %, 3 px 69 → 67 %, 4 px 98 → 95 %).
* **Status.** Whether a 4 px offset (≈ 1 mm) is a defect is a specification question; reported.
