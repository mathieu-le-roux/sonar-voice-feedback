#!/usr/bin/env bash
# Whisper decoding on CPU is not bit-for-bit repeatable, so report several runs.
set -e; export PYTHONPATH=src; P=${1:-rules}; N=${2:-3}
for i in $(seq ${START:-1} $N); do
  python -m sonar.pipeline data/audio/*.wav --provider $P --out out/results_${P}_$i.json >/dev/null
  python -m sonar.evaluate --results out/results_${P}_$i.json --report out/report_${P}_$i.json >/dev/null
done
python - <<PY
import json,glob,statistics as st
R=[json.load(open(f)) for f in sorted(glob.glob("out/report_${P}_*.json"))]
for k in R[0]:
    v=[r[k] for r in R]; print(f"{k}: mean {st.mean(v):.3f}  min {min(v):.3f}  max {max(v):.3f}")
PY
