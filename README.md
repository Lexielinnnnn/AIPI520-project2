# Clinical Trial Project — Part A

Fetch ClinicalTrials.gov API v2 records by NCT ID and produce one row per trial.
This is the data pipeline, not the model or student-authored assignment writeup.
Python 3.10+ recommended. No API key required.

## Install (macOS / Linux)

```bash
cd clinical_trial_part_a
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Test before Yang sends IDs

```bash
python fetch_trials.py fetch --ids examples/smoke_ids.txt --data-dir smoke_data
python fetch_trials.py parse --ids examples/smoke_ids.txt --data-dir smoke_data
```

The example ID is ONLY a connectivity/schema test. It is not claimed to be in TOP.
Do not combine smoke_data with the main study sample.

## Run with Yang's IDs

Create `top_nctids.txt`, one NCT ID per line, or supply a CSV containing `nctid`.
Use the exact published TOP Phase II membership, including flagged phase differences.

```bash
python fetch_trials.py fetch --ids top_nctids.txt
python fetch_trials.py parse --ids top_nctids.txt
```

Once Yang provides labels, original splits and TOP's phase:

```bash
python fetch_trials.py parse --ids top_nctids.txt --labels labels.csv --splits splits.csv --top-phases top_phases.csv
```

`labels.csv`: columns `nctid,label`, values 0 or 1.
`splits.csv`: columns `nctid,split`, values train, validation, test (`valid`/`val` are mapped to validation).
`top_phases.csv`: columns `nctid,phase`, TOP's phase as published (e.g. `phase 2`, `phase 1/phase 2`).
One CSV with `nctid,label,split,phase` can be passed to all three options.
Other aliases cause an error. Duplicate IDs (including split overlap) cause an error.
Trials whose current registry phase differs from TOP's are flagged (`phase_differs_from_top`)
and listed in `quality_report.json`; they stay in the benchmark.
No labels are inferred from Completed; no splits are derived from dates.
Record TOP release/source with Yang before final experiments.

## Outputs and recovery

- `data/raw/NCTxxxxxxxx.json`: complete API study plus source URL and retrieval timestamp.
- `fetch_report.json`: exact requested IDs, successes, errors, input duplicates.
- `failed_ids.csv`: failed IDs with errors; can itself be passed to --ids for retries.
- `trials.parquet`: one row per successfully fetched requested ID; optional label/split columns.
- `columns.csv`: column names, data types and nonmissing counts.
- `quality_report.json`: missing fields/records, phase flags and TOP phase mismatches, sidecar coverage,
  per-split counts, missing start dates, start-date precision, registered-after-start IDs, enrollment types.

Fetching waits 0.2 s between API requests (`--sleep` to change); ~6k TOP Phase II IDs take
roughly 30–60 minutes. Fetching resumes from valid cached records. Rerun the ORIGINAL list after failures to refresh
its full fetch report. `--refresh` deliberately replaces cached snapshots; use a new data directory
if you need to preserve the earlier snapshot. Partial failures exit with code 1, while saving
successful work. Parse only includes IDs in the supplied list, not unrelated cached records.
There is no automatic scope filtering: TOP membership is authoritative. Review phase flags.
JSON-valued nested fields preserve lists/dictionaries; decode with `json.loads` when needed.
Missing dates remain strings/null with separate date precision and actual/estimated fields.

## Feature safety / handoff to Snehal

The trial table is a HANDOFF table, NOT an approved feature matrix. Never pass all columns
straight into a model. Use an explicit feature allowlist agreed with Snehal.

- `lbl_*`: outcomes/status/completion/references for label audit only; never model inputs.
- `nctid`, label, split, URLs and retrieval timestamps: join/target/metadata, never inputs.
- `registry_enrollment`, its type, site count and countries: retained for review only.
  ESTIMATED does NOT prove a value was available at launch.
- Study design, summary, eligibility and derived MeSH terms can also change after launch.
  Current-record evaluation must be described as retrospective.
- Missing results flags are preserved as unknown, not converted into false.

- Dates are for timing checks and the history extension, never inputs: `start_date`,
  `first_submitted_date`, `first_posted_date`, `last_update_posted_date` (each with `_precision`,
  and `_type` = ACTUAL/ESTIMATED where the registry gives one; older records often have none).
  `registered_after_start` = first submitted after the start date (compared at the start date's
  precision), so no registry version exists from before launch.
- `top_phase`, `top_phase_norm`, `phase_registry_norm`, `phase_differs_from_top`,
  `registry_version_holder`: review metadata, never inputs.

Baseline candidates: conditions, condition MeSH terms and ancestors (disease area), keywords,
intervention MeSH terms, sponsor_class, collaborators.
Design candidates: allocation, masking, who_masked, intervention_model, primary_purpose, arms.
Text candidate: eligibility_text. These are candidate groups, not launch-verified features.
The model and exact feature choices belong to Part C.

## History extension (manual feasibility check)

This script fetches CURRENT records only; it does not claim to recover historical versions.
For a few IDs, inspect the official record history (the Record History tab on each study page; the
site refuses automated access to its history endpoint, so this is done by hand) and identify a publicly posted version at
or before the actual start date. If none exists, or dates are ambiguous, flag it as unresolved.
Save historical files separately; log ID, version/posting date, source, start date and precision.
Do not substitute today's record for a missing launch-time record. Compare both versions
with the same saved model only after normalizing them to a common schema.

## Documentation

- https://clinicaltrials.gov/data-api/api
- https://clinicaltrials.gov/data-api/about-api

No GitHub repository is created or published by this package. Share the sample Parquet,
columns.csv and quality_report.json with Yang and Snehal before the full run.
