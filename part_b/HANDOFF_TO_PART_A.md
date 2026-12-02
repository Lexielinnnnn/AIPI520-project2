# Part B → Part A handoff: TOP Phase II IDs, labels, splits

**For Lexie (and Lexie's Claude Code).** Branch `part-b`, folder `part_b/`. Run the 53-ID sample first, then the full list.

## Source

- TOP benchmark: https://github.com/futianfan/clinical-trial-outcome-prediction
- Commit: `8dc0497f23fdb84e2905da7655924a91e6e79798` (2025-06-25)
- Files: `data/phase_II_train.csv`, `data/phase_II_valid.csv`, `data/phase_II_test.csv`
- Rebuild: `python part_b/build_top_labels.py --top-repo <path to TOP clone>`

## Selection logic

None of our own. Every trial in TOP's published Phase II files is kept, with TOP's label, split and phase as supplied.

- Split comes from the file name (`valid` → `validation`); nothing is re-split by date.
- Combined-phase trials (`phase 1/phase 2`, `phase 2/phase 3`) are kept because TOP puts them in Phase II.
- Labels are not derived from status. For example, TOP marks 1,404 Completed trials as 0, so do not "fix" labels from `lbl_*` columns.

## Files

| File | Rows | Columns |
|---|---|---|
| `top_phase2_sample50.csv` | 53 | `nctid,label,split,phase` |
| `top_nctids_sample50.txt` | 53 | one ID per line |
| `top_phase2_all.csv` | 6,105 | `nctid,label,split,phase` |
| `top_nctids_all.txt` | 6,105 | one ID per line |
| `top_phase2_stats.json` | — | counts, success rates, phase mix, commit |

Sample: stratified by split × label, seed 520, at least 3 trials per cell (train 33 / validation 6 / test 14).

## Checks already passed

- All IDs match `NCT\d{8}`; 6,105 unique; no ID appears in two splits.
- Labels are all 0/1; no missing phase.
- `fetch_trials.read_sidecar()` accepts both CSVs for `label`, `split` and `phase`, and `read_ids()` gives the same IDs from the `.txt` and `.csv` files.
- **Not tested yet: the API fetch.** clinicaltrials.gov is blocked in Yang's environment, so the fetch must run on Lexie's machine.

| Split | N | Success (1) | Success rate | phase 2 / 1+2 / 2+3 |
|---|---|---|---|---|
| train | 4,005 | 1,914 | 47.8% | 3,448 / 399 / 158 |
| validation | 446 | 208 | 46.6% | 389 / 36 / 21 |
| test | 1,654 | 918 | 55.5% | 1,392 / 181 / 81 |
| **total** | **6,105** | 3,040 | 49.8% | |

## Step 1: sample (53 IDs)

```bash
git fetch origin part-b && git checkout origin/part-b -- part_b/
python fetch_trials.py fetch --ids part_b/top_nctids_sample50.txt --data-dir data_sample
python fetch_trials.py parse --ids part_b/top_nctids_sample50.txt --data-dir data_sample \
  --labels part_b/top_phase2_sample50.csv --splits part_b/top_phase2_sample50.csv \
  --top-phases part_b/top_phase2_sample50.csv
```

Pass criteria. Check these in `data_sample/quality_report.json` and `fetch_report.json`:

1. `failed_ids.csv` is empty, or every failure is explained (e.g. a record removed from the registry).
2. `splits`: requested = fetched = labeled. Expect train 33, validation 6, test 14.
3. `top_phase_missing_for_fetched_ids` is empty.
4. `phase_differs_from_top` lists only real mismatches, not formatting artifacts. TOP phases normalize to `PHASE2`, `PHASE1/PHASE2` and `PHASE2/PHASE3`.
5. Share `trials.parquet`, `columns.csv` and `quality_report.json` with Snehal and Yang.

## Step 2: full list (6,105 IDs, about 30–60 min)

Use a separate data directory so the sample and full runs stay apart:

```bash
python fetch_trials.py fetch --ids part_b/top_nctids_all.txt --data-dir data
python fetch_trials.py parse --ids part_b/top_nctids_all.txt --data-dir data \
  --labels part_b/top_phase2_all.csv --splits part_b/top_phase2_all.csv \
  --top-phases part_b/top_phase2_all.csv
```

If some IDs fail, retry with `--ids data/failed_ids.csv`, then rerun the **original** list so the fetch report is complete.

**If either step fails, do not edit the label files.** Send Yang the error and `quality_report.json`.

## What Yang does next

- Report match rates per split from Lexie's `quality_report.json`, and review `failed_ids` and `phase_differs_from_top` with Lexie.
- Build eligibility-text features from `eligibility_text`, keyed by `nctid`, for Snehal.
- Optional: a small label audit, saved in a separate file. TOP labels stay untouched.

## Notes for Snehal

- TOP's test split includes trials that were still ongoing in the TOP snapshot (e.g. 13 recruiting, 145 active). They are kept, and we describe the evaluation as benchmark-faithful.
- TOP's own CSVs also contain a `criteria` text column from TOP's snapshot. We use the registry `eligibility_text` from Part A, but the TOP text is available for comparison.
