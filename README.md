# ANOM_Flow_FastFlow

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36: Fashion classes normal, letters anomalous |
| Verdict | **pass** - converged, AUROC above 0.6 |
| Metric | AUROC = **0.7871** (reference: chance / trivial baseline = 0.5) |
| Training loss, first 10 % → last 10 % | -1.4484 → -1.67502 |
| Compute | 0.015 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

FastFlow (Yu et al. 2021) simplified: 4 affine coupling blocks (3x3 conv) on frozen layer2 features; normal train 7433, test 6699 (4848 anomalies); steps 3000

## Method and Workshop deviations

See the docstring at the top of `code/anom.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/anom.py --model fastflow
python - <<'EOF'
import json; print(json.load(open("runs/anom_fastflow/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
