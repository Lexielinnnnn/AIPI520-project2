# Part C model commands

Run from the repository root with Python 3.11 and Git.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r part_c/requirements.txt
git fetch --no-tags origin part-a part-b
mkdir -p inputs/sample inputs/full
git show 33f5e28498cb64cf73ab9e58871ffaae124b82a0:outputs/sample/trials.parquet > inputs/sample/trials.parquet
git show 33f5e28498cb64cf73ab9e58871ffaae124b82a0:outputs/full/trials.parquet > inputs/full/trials.parquet
git show 11d9b517e724c591f0b5b2415e147208dc84b98d:part_b/top_phase2_sample50.csv > inputs/sample/labels.csv
git show 11d9b517e724c591f0b5b2415e147208dc84b98d:part_b/top_phase2_all.csv > inputs/full/labels.csv

python part_c/model.py train --cohort sample --trials inputs/sample/trials.parquet --labels inputs/sample/labels.csv --output runs/sample
python part_c/model.py train --cohort full --trials inputs/full/trials.parquet --labels inputs/full/labels.csv --output runs/full
trial=$(python -c 'import json; print(json.load(open("runs/full/metrics.json"))["demo_trial"])')
python part_c/model.py predict --trials inputs/full/trials.parquet --model runs/full/model.joblib --nctid "$trial"
```

The sample checks integration. The full run produces:

- `metrics.json` with validation choices, test scores, and paired bootstrap intervals for differences in average precision.
- `test_predictions.csv` with one row per held-out trial.
- `evaluation.png` with precision–recall and calibration curves.
- `error_examples.csv` with up to one confident error in each direction.
- `model.joblib` with the validation-selected model and fitted encoders.

Average precision and trapezoidal PR-AUC are reported separately. The evaluation is retrospective and uses current registry records with the pinned TOP split assignments and labels.

## Score the archived design records

```sh
python part_c/history.py --launch part_c/history_launch.csv --trials inputs/full/trials.parquet --model runs/full/design_model.joblib --output runs/full/history_comparison.csv
```

The archive lists the study version and posting date for each case. For month-only start dates, the check uses the first day of the month. Sponsor class comes from the current registry when the sponsor name agrees with the archive. This comparison uses study design and basic information. Later eligibility-text changes are outside its scope. See Part A's `history_manual.csv` for the descriptive eligibility audit.

## Score other matched historical versions

Pass one row per version per trial. The table needs `nctid`, `snapshot` (`launch` or `current`), and the saved model's inputs from `metrics.json`. Include only launch snapshots with verified availability on or before trial start. The descriptive audit notes alone do not contain the original inputs.

```sh
python part_c/model.py compare-history --pairs path/to/matched_versions.csv --model runs/full/model.joblib --output runs/full/history_comparison.csv
```


## Eligibility validation follow-up

Use the same `part_c/requirements.txt` environment for the follow-up. It pins scikit-learn 1.8.0. The workflow checks Part B's parser, verifies the feature table joins one-to-one and agrees with the raw-text PDQ parser, then rebuilds Part B's TF-IDF/SVD under that pin. It does not load the earlier Part B joblib.

Run the validation command in `.github/workflows/eligibility-validation.yml` after extracting the pinned handoffs. All variants use the same non-PDQ validation IDs and fixed logistic regularization. The design-only controls distinguish the effect of changing training rows from the effect of adding text. The Part B variant combines study design with keyword flags, numeric-threshold and time-window counts, and refitted SVD components. Explicit format flags and header-dependent counts are outside its input list. The job publishes validation metrics, paired AP comparisons, and one-row featurization parity checks. The original held-out evaluation and its demo are the primary results.
