# Part B → Part C: eligibility-criteria text features

**For Snehal (and Snehal's coding agent).** Branch `part-b`, folder `part_b/`. This branch also contains Lexie's latest `part-a` (merged), so `outputs/full/trials.parquet` is available here.

## What to use

`part_b/outputs/eligibility_features.parquet` has one row per `nctid` (6,105 rows, 98 feature columns). It joins 1:1 to `outputs/full/trials.parquet` on `nctid`; every TOP Phase II trial has a row.

```python
import pandas as pd
trials = pd.read_parquet('outputs/full/trials.parquet')
elig = pd.read_parquet('part_b/outputs/eligibility_features.parquet')
df = trials.merge(elig, on='nctid', how='left', validate='one_to_one')
```

| Group | Columns | Notes |
|---|---|---|
| Simple (33) | `elig_*` except `elig_svd_*` and `elig_format` | Counts, lengths, structure and 17 keyword flags. Interpretable, good for SHAP and slides |
| Text (64) | `elig_svd_00` … `elig_svd_63` | TF-IDF (1–2 grams, numbers → NUM) + TruncatedSVD, **fitted on the train split only** |
| Categorical (1) | `elig_format` | `incl_excl` / `incl_or_excl_only` / `pdq` / `unstructured`. Already one-hot as `elig_is_incl_excl` and `elig_is_pdq` |

Every column is described in `part_b/outputs/eligibility_feature_dictionary.csv`.

**NaN is intentional.** `elig_n_incl`, `elig_n_excl`, `elig_incl_words`, `elig_excl_words` and `elig_excl_incl_ratio` are NaN for the 690 trials without both inclusion and exclusion headers. The split is undefined there; it is not zero. Impute and add a missing indicator, or use a tree model.

## Leakage and validity

- The builder reads only `nctid`, `split` and `eligibility_text`. No label, status, date or result is used.
- TF-IDF vocabulary and SVD are fitted on the 4,005 train trials, then applied to validation and test.
- The text is the **current** registry version and may have been amended after launch (see Part A's caveats), so results are retrospective.

## ⚠️ Two things to know before modeling

1. **`elig_is_pdq` is an era proxy. Consider dropping it.** The NCI PDQ layout ("DISEASE CHARACTERISTICS / PATIENT CHARACTERISTICS") occurs in 386 train and 45 validation trials but **0 test trials**, because it is an old registry format. In train, PDQ trials succeed 25.4% of the time vs 50.2% for the rest. The model could learn "old format → failure", which cannot transfer to the test set. Recommendation: exclude `elig_is_pdq` and `elig_format` from the model (or check that removing them does not change results), and keep the other features.
2. **Part of the signal is disease area (oncology).** The strongest single features are cancer-trial markers: performance status (ECOG/Karnofsky), histologic confirmation, measurable disease, life expectancy and brain metastases. All of them point to failure, and oncology trials succeed less often in TOP (37.3% vs 60.2% in train). The signal does not disappear within each group, though (see the check below). This is why the planned comparison (basic info, incl. conditions → + design → + eligibility) is the right test of added value.

## Sanity check (train → validation only; test never touched)

`part_b/eligibility_signal_check.py` → `part_b/outputs/eligibility_signal_check.json`. Logistic regression on eligibility features **only**:

| Features | Val AUROC | Val PR-AUC |
|---|---|---|
| Simple (33) | 0.700 | 0.639 |
| SVD (64) | 0.714 | 0.678 |
| Simple + SVD | 0.719 | 0.686 |
| Oncology flag only (reference) | 0.654 | 0.569 |
| Simple + SVD, within oncology (n=230) | 0.624 | — |
| Simple + SVD, within non-oncology (n=216) | 0.682 | — |

Validation base rate: 0.466. The oncology flag (condition MeSH contains "neoplasm") was built only for this check and is not a feature in the parquet. These numbers are **not** the project's results: they only show that the features carry signal beyond disease area. Final numbers come from Part C.

## Scoring one trial (demo)

```python
import sys; sys.path.insert(0, 'part_b')   # the .joblib needs this module importable
from eligibility_features import featurize_one
row = featurize_one(criteria_text, model_path='part_b/outputs/eligibility_tfidf_svd.joblib')
```

This returns the same 98 columns. It was verified to match the parquet exactly for 15 trials (5 per split). The `.joblib` was saved with scikit-learn 1.9.1. If your version differs and loading fails, rebuild it (takes about 20 s, and the output is deterministic):

```bash
python part_b/eligibility_features.py --trials outputs/full/trials.parquet
```

## How the parser works (for the writeup)

- Registry markdown escapes (`\>`, `\<`, `\^`) are unescaped.
- Section headers: `Inclusion/Exclusion Criteria`, including `Key/Main/Primary …`, bulleted (`* Exclusion Criteria:`), dashed (`-INCLUSION CRITERIA:`) and inline (`DISEASE CHARACTERISTICS: text…`) forms. A bulleted line counts as a header only if it ends with `:` or contains "criteria", so list items like "* Exclusion of patients with…" are not headers.
- If there is an exclusion header but no inclusion header, the criteria before it are treated as inclusion (`elig_incl_inferred = 1`; 11 trials).
- A criterion is a bullet or numbered line. A section without bullets counts non-empty lines. Totals are sums over sections, so `n_items ≥ n_incl + n_excl` always holds (checked: 0 violations).
- Coverage: 5,415 / 6,105 (88.7%) split cleanly into inclusion and exclusion; 7 of those have one empty side.
- Tests: `python -m pytest part_b/test_eligibility_features.py` (9 tests, including the edge cases above).

## Not done

- **PubMedBERT embeddings.** HuggingFace is blocked in the build environment. TF-IDF+SVD is the text representation. Embeddings remain an optional extension: encode `eligibility_text` (or `incl`/`excl` separately) on a machine with HuggingFace access, use the same `nctid` key and keep the model frozen (no fitting on test).
- **Label audit.** Optional, not started.

## Files

| File | What |
|---|---|
| `eligibility_features.py` | Builder + `featurize_one` |
| `test_eligibility_features.py` | Parser unit tests |
| `eligibility_signal_check.py` | Train → validation sanity check (no test) |
| `outputs/eligibility_features.parquet` | Features, 6,105 × 99 (incl. `nctid`) |
| `outputs/eligibility_feature_dictionary.csv` | Column definitions |
| `outputs/eligibility_tfidf_svd.joblib` | Fitted TF-IDF+SVD (train only) |
| `outputs/eligibility_qc.json` | Parse coverage by split, consistency checks, summary stats |
| `outputs/eligibility_signal_check.json` | Sanity-check metrics + univariate train AUROCs |
