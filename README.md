# Phase II clinical trial outcome prediction

This repository trains models that estimate the probability of a positive outcome as labeled by the TOP benchmark. The evaluation uses the frozen registry records and TOP splits included in this repository.

## Project writeup

### What we wanted to predict

A trial record tells us what the study is testing, how it is set up, and who can take part. We wanted to know how much of that information helps predict the trial's outcome. Our starting point was the condition and sponsor type. We then asked how much we gained by adding study design and, after that, eligibility criteria.

We focused on the Phase II group in the [Trial Outcome Prediction benchmark](https://github.com/futianfan/clinical-trial-outcome-prediction), or TOP. Phase II is where trials study efficacy and dosing, so keeping to one benchmark group gave us a more consistent problem than pooling phases with different goals. We used the binary labels published by TOP. In this project, a probability of success means a probability of a positive TOP label. Using those labels let us start from a consistent definition instead of trying to infer success from whether a study finished.

### What we let the model see

We used TOP's Phase II files at commit `8dc0497` and pulled the corresponding records from the [ClinicalTrials.gov API](https://clinicaltrials.gov/data-api/how-download-study-records) on November 29, 2026. We kept the raw records, extracted the fields we needed, and joined the resulting table to the published labels using the NCT ID, the registry's trial identifier. All 6,105 IDs matched. We checked for duplicates and split overlap and kept the original TOP membership even where a later registry record listed a different phase. That kept the experiment tied to a cohort we could reproduce.

![ClinicalTrials.gov records and TOP labels join by NCT ID into 6,105 trials. The published split has 4,005 training, 446 validation, and 1,654 test trials.](docs/data-flow.svg)

One trial made the risk of leakage easy to see. It planned to enroll 225 people, but the later record shows only five actually enrolled. The trial had stopped after slow recruitment and a sponsor decision. Giving the model the final enrollment would let it use something that happened after the trial began. Across the full dataset, about 91% of the later records listed actual enrollment. We excluded enrollment, final status, stopping reasons, completion dates, and posted results. We used later registry snapshots for the main experiment, so fields such as masking or eligibility can reflect changes made after launch. [Registry history example](https://clinicaltrials.gov/study/NCT03029832?tab=history)

### How we made the comparisons

We kept the TOP split of 4,005 training trials, 446 validation trials, and 1,654 test trials. We fit the models and feature transformations on training data, used validation to choose settings, and held the test trials back for the final comparison. This was one of the ideas from class that mattered most here. Once a score starts influencing your choices, it loses its value as an independent check of those choices. Using the same test trials for every model also meant each comparison used the same mix of cases.

We started with a constant baseline that assigns every trial the success rate from the training set. We then trained three logistic regression models. The first used condition and sponsor type. The second added design fields such as allocation, masking, and the number of treatment arms. The third kept those fields and added the eligibility text. We used TF-IDF to turn words and short phrases into weighted numeric inputs and learned the vocabulary on training records alone. The wording can describe the patients a study wants to enroll in more detail than the condition name. We kept the model type fixed across these three steps so we could see what each set of inputs added. We also compared XGBoost and logistic regression using the same basic and design fields to see if the tree model could do more with that information.

### What the results showed

Average precision (AP) was our main measure because it rewards placing positive trials near the top of the ranked list. The constant baseline has no basis for ranking trials, so its AP is the positive share of the test set. We also tracked the Brier score, which measures the average squared error of the predicted probabilities. Lower is better for Brier.

![Test average precision was 0.555 for the constant baseline, 0.691 with basic inputs, 0.697 with design, 0.709 with eligibility, and 0.677 for XGBoost with the design inputs.](docs/test-average-precision.svg)

| Model | Test AP | Test AUROC | Test Brier |
| --- | ---: | ---: | ---: |
| Constant baseline | 0.5550 | 0.5000 | 0.2529 |
| Logistic regression, basic | 0.6906 | 0.6492 | 0.2375 |
| Logistic regression, basic and design | 0.6966 | 0.6489 | 0.2334 |
| Logistic regression, basic, design and eligibility | 0.7088 | 0.6606 | 0.2297 |
| XGBoost, basic and design | 0.6767 | 0.6334 | 0.2374 |

Condition and sponsor type did a lot of the work. The design fields added 0.0060 AP, and the paired 95% bootstrap interval ran from −0.0157 to +0.0280. That left us unsure how much design helped by itself. Eligibility text added 0.0121 AP after design, with an interval of +0.0070 to +0.0171. It was a modest gain, but it held up when we resampled the same test trials for both models. XGBoost scored about 0.020 AP below logistic regression with the same inputs. On this dataset, adding the eligibility information helped more than switching to the tree model. [Test evaluation](https://github.com/Lexielinnnnn/AIPI520-project2/actions/runs/46991895106)

The eligibility model also brought the Brier score down from 0.2529 for the constant to 0.2297. Its probability estimates had lower average squared error on these trials. The calibration plot in the evaluation run shows how predicted probabilities compare with the observed positive rates.

We also checked whether the text model was learning an older National Cancer Institute template. It appeared in 386 training trials and zero test trials. On the same 401 validation trials without that template, the text model's AP was 0.7496 with all training cases and 0.7558 with those older records removed. The interval for the difference included zero. The alternate engineered text features also did not improve on their corresponding design model in that check. These were validation comparisons, separate from the final test results. [Eligibility sensitivity run](https://github.com/Lexielinnnnn/AIPI520-project2/actions/runs/46991895129)

### What we would do next

Our saved model gave a cystic fibrosis trial in the test set, NCT01132482, a 38.4% probability of a positive TOP outcome. TOP labeled it positive, so a 50% cutoff would miss the trial. That example helped us explain what the model returns and what can go wrong on an individual case even when the overall ranking improves.

The question we would work on next is whether the same gain holds at launch. We reviewed the registry histories of five test trials. All five switched from planned to actual enrollment, and the participant count changed in four. Eligibility criteria changed materially in two, and masking changed in one. The primary outcomes and trial phases stayed substantively the same in this group.

We scored both versions of the record for four of those trials with the same design model. For the trial that enrolled five people, the recorded masking changed and the score moved from 52.8% to 52.1%. That example shows how the registry version can affect a prediction for the same trial. To measure launch performance, we would collect more archived records, include the original eligibility text, and repeat the model comparison using only the fields available at the time of prediction. [Registry audit](outputs/history_manual.csv) · [Archive scoring code](part_c/history.py)

## Reproduce the results

Run from the root of a fresh checkout of the submission commit. Use Python 3.11. On macOS, install the [OpenMP runtime](https://formulae.brew.sh/formula/libomp) with Homebrew before training XGBoost:

```bash
brew install libomp
```

If Homebrew isn't available, create a conda environment instead and install XGBoost from conda-forge before the steps below (`conda create -n aipi520 python=3.11 -y`, `conda activate aipi520`, `conda install -c conda-forge xgboost=3.1.3 -y`), then skip the `venv` lines.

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

The reproduction commands above use the bundled Parquet files. To fetch a new registry snapshot, run the commands below from the repository root. Use a fresh output directory. This example uses `data` for both steps. Allow about 30 to 60 minutes for the full fetch.

```bash
python -m pip install -r requirements.txt
python fetch_trials.py fetch --ids part_b/top_nctids_all.txt --data-dir data
python fetch_trials.py parse --ids part_b/top_nctids_all.txt --data-dir data \
  --labels part_b/top_phase2_all.csv --splits part_b/top_phase2_all.csv \
  --top-phases part_b/top_phase2_all.csv
```

The fetch step saves the raw records, `fetch_report.json`, and `failed_ids.csv` in `data/`. The parse step writes `trials.parquet`, `columns.csv`, and `quality_report.json` there. Registry records change over time, so a new snapshot can differ from the one used for the submitted results.
