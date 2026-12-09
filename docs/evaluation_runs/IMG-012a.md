# IMG-012a (development seeds)

Baseline: `IMG-008 interior unsharp` · New: `IMG-012a unsharp amount 0.5` · split `dev`

| Metric | Baseline | New | Δ |
|---|---|---|---|
| Recall | 89.11% | 88.85% | -0.26% |
| Precision | 100% | 100% | +0% |
| Accuracy | 92.74% | 92.56% | -0.18% |
| FPR | 0% | 0% | +0% |
| FNR | 10.89% | 11.15% | +0.26% |
| FP | 0 | 0 | +0 |
| FN | 784 | 803 | +19 |
| AUROC (fused score) | 0.9562 | 0.9561 | -0.0001 |
| Recall at max. good score | 89.85% | 89.71% | -0.14% |
| Good parts, fused score p95 | 0.4 | 0.4 | +0 |
| ms/part (parallel run, indicative) | 13.91 | 14.77 | +0.86 |

| Condition | FP | FN | Recall |
|---|---|---|---|
| nominal | 0→0 | 132→136 | 0.9083→0.9056 |
| noise | 0→0 | 136→140 | 0.9056→0.9028 |
| blur | 0→0 | 136→144 | 0.9056→0.9000 |
| drift | 0→0 | 133→136 | 0.9076→0.9056 |
| subtle | 0→0 | 247→247 | 0.8285→0.8285 |

| Defect type | FN | Detection | median score |
|---|---|---|---|
| missing | 0→0 | 100.0%→100.0% | 28.767→28.767 |
| blind | 0→0 | 100.0%→100.0% | 26.333→26.417 |
| position | 0→0 | 100.0%→100.0% | 19.4→19.4 |
| diameter | 0→0 | 100.0%→100.0% | 19.9→19.9 |
| extra | 0→0 | 100.0%→100.0% | 13.133→13.133 |
| scratch | 474→492 | 47.3%→45.3% | 0.8→0.767 |
| stain | 310→311 | 65.6%→65.4% | 10.467→10.4 |
| corner | 0→0 | 100.0%→100.0% | 22.933→22.933 |

Image flips: 0 improved, 19 worsened.
