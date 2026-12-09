# IMG-018b – line cleanup of the deviation map inside the material

Baseline: `IMG-017 scale compensation + size check` · New: `IMG-018b line cleanup interior` · split `dev`

| Metric | Baseline | New | Δ |
|---|---|---|---|
| Recall | 89.11% | 90.15% | +1.04% |
| Precision | 100% | 100% | +0% |
| Accuracy | 92.74% | 93.44% | +0.7% |
| FPR | 0% | 0% | +0% |
| FNR | 10.89% | 9.85% | -1.04% |
| FP | 0 | 0 | +0 |
| FN | 784 | 709 | -75 |
| AUROC (fused score) | 0.9562 | 0.9568 | +0.0006 |
| Recall at max. good score | 89.85% | 90.62% | +0.77% |
| Good parts, fused score p95 | 0.4 | 0.4 | +0 |
| ms/part (parallel run, indicative) | 17.57 | 15.81 | -1.76 |

| Condition | FP | FN | Recall |
|---|---|---|---|
| nominal | 0→0 | 132→120 | 0.9083→0.9167 |
| noise | 0→0 | 136→120 | 0.9056→0.9167 |
| blur | 0→0 | 136→121 | 0.9056→0.9160 |
| drift | 0→0 | 133→120 | 0.9076→0.9167 |
| subtle | 0→0 | 247→228 | 0.8285→0.8417 |

| Defect type | FN | Detection | median score |
|---|---|---|---|
| missing | 0→0 | 100.0%→100.0% | 28.767→28.767 |
| blind | 0→0 | 100.0%→100.0% | 26.333→26.333 |
| position | 0→0 | 100.0%→100.0% | 19.4→19.4 |
| diameter | 0→0 | 100.0%→100.0% | 19.9→19.9 |
| extra | 0→0 | 100.0%→100.0% | 13.133→13.133 |
| scratch | 474→401 | 47.3%→55.4% | 0.8→2.867 |
| stain | 310→308 | 65.6%→65.8% | 10.467→10.5 |
| corner | 0→0 | 100.0%→100.0% | 22.767→22.767 |

Image flips: 75 improved, 0 worsened.
