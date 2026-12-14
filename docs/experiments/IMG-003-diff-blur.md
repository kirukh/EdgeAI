# IMG-003 – Diff blur sensitivity

Date: 2026-12-11
Branch: claude/edgeai-optimization-2026-12-11

## Hypothesis

The current `diff` method applies a 5 px Gaussian blur before calculating the reference-difference map. Strong blur can suppress small real defects. A controlled sweep of 1, 3, 5 and 7 px should show whether the current value is justified.

## Change

Only the evaluation grid was extended. Production defaults were not changed.

Configurations:
- `diff[norm,blur=1]`
- `diff[norm,blur=3]`
- `diff[norm,blur=5]`
- `diff[norm,blur=7]`

## Evaluation

Run on the same labelled dataset and compare:
- false-positive rate on OK parts
- overall recall
- recall per defect type
- mean inspection time

Do not choose a winner from a single synthetic image or visual impression.

## Decision

Pending measured results.

## Rule

If a value is accepted, change the production default only after the evaluation supports it and the existing test suite passes. Otherwise keep the existing default and record the rejection.
