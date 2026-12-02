#!/usr/bin/env bash
# Run from the bundled dataset in the current checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-models}" in
  models)
    for cohort in sample full; do
      if [ "$cohort" = sample ]; then
        labels=part_b/top_phase2_sample50.csv
      else
        labels=part_b/top_phase2_all.csv
      fi
      trials="outputs/$cohort/trials.parquet"
      output="runs/$cohort"
      python part_c/model.py train --cohort "$cohort" --trials "$trials" \
        --labels "$labels" --output "$output"
      trial=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["demo_trial"])' "$output/metrics.json")
      python part_c/model.py predict --trials "$trials" --model "$output/model.joblib" \
        --nctid "$trial" | tee "$output/demo.json"
      python - "$output" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

output = Path(sys.argv[1])
demo = json.loads((output / "demo.json").read_text())
with (output / "test_predictions.csv").open(newline="") as f:
    expected = next(row for row in csv.DictReader(f) if row["nctid"] == demo["nctid"])
if not math.isclose(float(expected[demo["model"]]), demo["top_success_probability"], abs_tol=1e-10):
    raise SystemExit("The saved model did not reproduce the held-out prediction.")
PY
    done
    python part_c/history.py --launch part_c/history_launch.csv \
      --trials outputs/full/trials.parquet --model runs/full/design_model.joblib \
      --output runs/full/history_comparison.csv
    ;;
  eligibility)
    PYTHONPATH=part_b python part_c/eligibility_validation.py \
      --trials outputs/full/trials.parquet --labels part_b/top_phase2_all.csv \
      --eligibility part_b/outputs/eligibility_features.parquet \
      --part-b-commit 5f5751547a82c6abbf533ea3171bd1f07b5fe36c \
      --output runs/eligibility_validation
    ;;
  *)
    printf 'Usage: bash part_c/reproduce.sh [models|eligibility]\n' >&2
    exit 2
    ;;
esac
