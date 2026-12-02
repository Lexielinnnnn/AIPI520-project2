# Part C reproduction

Start with the [root setup guide](../README.md). All commands below run from the repository root with that environment active.

```bash
bash part_c/reproduce.sh
bash part_c/reproduce.sh eligibility
```

The first command trains on the bundled sample and full cohorts, verifies labels and splits against Part B, checks the one-trial prediction, and runs the four-trial design-history comparison. The second runs the separate non-PDQ eligibility comparison on validation trials.

## Score one trial

After training, score a trial present in the bundled cohort:

```bash
python part_c/model.py predict --trials outputs/full/trials.parquet \
  --model runs/full/model.joblib --nctid NCT01132482
```

Use the saved model generated in the same Python environment. The probability estimates the TOP outcome label.

## Outputs

| Path | Contents |
| --- | --- |
| `runs/full/metrics.json` | Held-out metrics, validation choices, and paired average-precision intervals |
| `runs/full/test_predictions.csv` | Predictions for the original 1,654 held-out trials |
| `runs/full/evaluation.png` | Precision–recall and calibration plots |
| `runs/full/error_examples.csv` | Up to one confident error in each direction |
| `runs/full/model.joblib`, `runs/full/demo.json` | Selected model and a checked prediction from that model |
| `runs/full/history_comparison.csv` | Paired probabilities for four trials using design inputs |
| `runs/eligibility_validation/` | Validation metrics, paired comparisons, predictions, and the rebuilt Part B transformer |

Average precision and trapezoidal PR-AUC are reported separately. The history check compares design fields only. The main evaluation uses current registry records.

The follow-up rebuilds Part B's transformer under scikit-learn 1.8.0 from non-PDQ training records. The committed Part B joblib uses the earlier build environment and is unnecessary for this run. The held-out comparison remains the primary result.

To compare different historical pairs using the selected model, supply one row per version with `nctid`, `snapshot` (`launch` or `current`), and the saved model's input fields:

```bash
python part_c/model.py compare-history --pairs path/to/matched_versions.csv \
  --model runs/full/model.joblib --output runs/full/other_history_comparison.csv
```

Use documented historical feature values from a version available on or before the trial start.
