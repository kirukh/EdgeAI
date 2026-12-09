# Baseline vs. final (development seeds)

Baseline: `baseline` · New: `IMG-008 interior unsharp` · split `dev`

| Metric | Baseline | New | Δ |
|---|---|---|---|
| Recall | 88.35% | 89.11% | +0.76% |
| Precision | 100% | 100% | +0% |
| Accuracy | 92.23% | 92.74% | +0.51% |
| FPR | 0% | 0% | +0% |
| FNR | 11.65% | 10.89% | -0.76% |
| FP | 0 | 0 | +0 |
| FN | 839 | 784 | -55 |
| AUROC (fused score) | 0.9561 | 0.9562 | +0.0001 |
| Recall at max. good score | 89.29% | 89.85% | +0.56% |
| Good parts, fused score p95 | 0.4 | 0.4 | +0 |
| ms/part (parallel run, indicative) | 12.93 | 13.91 | +0.98 |

| Condition | FP | FN | Recall |
|---|---|---|---|
| nominal | 0→0 | 144→132 | 0.9000→0.9083 |
| noise | 0→0 | 147→136 | 0.8979→0.9056 |
| blur | 0→0 | 161→136 | 0.8882→0.9056 |
| drift | 0→0 | 140→133 | 0.9028→0.9076 |
| subtle | 0→0 | 247→247 | 0.8285→0.8285 |

| Defect type | FN | Detection | median score |
|---|---|---|---|
| missing | 0→0 | 100.0%→100.0% | 29.0→28.767 |
| blind | 0→0 | 100.0%→100.0% | 26.4→26.333 |
| position | 0→0 | 100.0%→100.0% | 19.483→19.4 |
| diameter | 0→0 | 100.0%→100.0% | 19.533→19.9 |
| extra | 0→0 | 100.0%→100.0% | 13.333→13.133 |
| scratch | 528→474 | 41.3%→47.3% | 0.613→0.8 |
| stain | 311→310 | 65.4%→65.6% | 10.283→10.467 |
| corner | 0→0 | 100.0%→100.0% | 23.033→22.933 |

Image flips: 58 improved, 3 worsened.
