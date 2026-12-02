# Phase II clinical trial outcome prediction

This repository trains models that estimate the probability of a positive outcome as labeled by the TOP benchmark. The evaluation uses the frozen registry records and TOP splits included in this repository.

## Reproduce the results

Run from the root of a fresh checkout of the submission commit. Use Python 3.11. On macOS, install the [OpenMP runtime](https://formulae.brew.sh/formula/libomp) with Homebrew before training XGBoost:

```bash
brew install libomp
```

Then run these commands on macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r part_c/requirements.txt
python -m pip check
bash part_c/reproduce.sh
```

The requirements select SciPy 1.16 or later on macOS and retain the original Linux pin. The script checks the 53-trial sample, trains and evaluates on the full 6,105-trial cohort, checks the saved model's one-trial prediction, and reproduces the archived design comparison. It uses the bundled input files and does not require contacting the trial registry or fetching another branch.

To run the separate non-PDQ eligibility comparison in the same environment:

```bash
bash part_c/reproduce.sh eligibility
```

See [Part C commands and outputs](part_c/README.md) for individual commands and output files.

## Repository contents

| Location | Purpose |
| --- | --- |
| [`fetch_trials.py`](fetch_trials.py) and [`outputs/`](outputs/) | Registry collection, frozen sample and full inputs, and data quality reports |
| [`part_b/`](part_b/) | TOP labels and splits, eligibility features, and [feature documentation](part_b/ELIGIBILITY_FEATURES.md) |
| [`part_c/`](part_c/) | Model training, evaluation, prediction, and sensitivity checks |
| [`runs/`](part_c/README.md#outputs) | Local metrics, plots, predictions, and models created by the reproduction commands |

The primary experiment and the validation follow-up use separate outputs. The primary evaluation uses current registry records. The historical comparison is a separate four-trial check of study design inputs.

## Rebuild trial data separately

The submission results use the checked-in Parquet files. To collect a new registry snapshot, follow [the data pipeline instructions](part_b/HANDOFF_TO_PART_A.md) and use a separate output directory. See [ClinicalTrials.gov data access](https://clinicaltrials.gov/data-api/how-download-study-records) and the [TOP benchmark](https://github.com/futianfan/clinical-trial-outcome-prediction) for the data sources.
