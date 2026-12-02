"""Compare eligibility models on a common non-PDQ validation cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from model import SEED, SPLITS, load_table, matrices, metrics, verify

EXPECTED_PDQ = {"train": 386, "validation": 45, "test": 0}
CONTENT_FIELDS = ("elig_n_thresholds", "elig_n_time_windows")
PAIRS = (
    ("raw_tfidf_no_pdq", "raw_tfidf_all"),
    ("design_no_pdq", "design_all"),
    ("raw_tfidf_no_pdq", "design_no_pdq"),
    ("part_b_content_no_pdq", "design_no_pdq"),
    ("part_b_content_no_pdq", "raw_tfidf_no_pdq"),
)


def read_part_b(trials, path, builder):
    table = load_table(path)
    expected = set(builder.describe()["feature"]) | {"nctid"}
    if set(table) != expected:
        raise ValueError(f"Unexpected Part B columns: missing={sorted(expected - set(table))}, "
                         f"extra={sorted(set(table) - expected)}")
    if table.nctid.isna().any() or table.nctid.duplicated().any():
        raise ValueError("Part B must contain one row for each NCT ID")
    if set(table.nctid) != set(trials.nctid):
        raise ValueError("Part B and the trial cohort have different NCT IDs")
    return table.set_index("nctid").reindex(trials.nctid)


def normalize_inputs(train, validation):
    if train.isna().any().any() or validation.isna().any().any():
        raise ValueError("Unexpected missing value in the approved content-only Part B features")
    scaler = StandardScaler().fit(train)
    return csr_matrix(scaler.transform(train)), csr_matrix(scaler.transform(validation))


def part_b_inputs(train, validation, builder):
    train_text = train.eligibility_text.fillna("")
    validation_text = validation.eligibility_text.fillna("")
    pipe = builder.fit_svd(train_text)
    fields = [*CONTENT_FIELDS, *(f"elig_kw_{key}" for key in builder.FLAGS)]
    blocks = []
    for pool, texts in ((train, train_text), (validation, validation_text)):
        content = pd.DataFrame([builder.simple_features(t) for t in texts], index=pool.index)[fields]
        svd = builder.svd_frame(pipe, texts, pool.index)
        blocks.append(pd.concat((content, svd), axis=1))
    train_x, validation_x = normalize_inputs(*blocks)
    return train_x, validation_x, blocks[1], pipe


def predict_variant(train, validation, variant, builder, output):
    group = "text" if variant == "raw" else "design"
    x_train, structured, text = matrices(train, group)
    x_val, _, _ = matrices(validation, group, structured, text)
    selected = []
    if variant == "part_b":
        add_train, add_val, batch, pipe = part_b_inputs(train, validation, builder)
        selected = list(batch.columns)
        path = output / "part_b_non_pdq_transformer.joblib"
        joblib.dump(pipe, path, compress=3)
        for i in sorted({0, len(validation) // 2, len(validation) - 1}):
            row = builder.featurize_one(validation.eligibility_text.fillna("").iloc[i], model_path=path)
            np.testing.assert_allclose(row[selected].to_numpy()[0], batch.iloc[i].to_numpy(),
                                       atol=1e-10, rtol=1e-8)
        x_train = hstack((x_train, add_train), format="csr")
        x_val = hstack((x_val, add_val), format="csr")
    # Fix C in advance so the comparison changes features or cohort, not tuning.
    model = LogisticRegression(C=1.0, solver="liblinear", max_iter=2_000, random_state=SEED)
    model.fit(x_train, train.label)
    return model.predict_proba(x_val)[:, 1], selected


def paired_ap(y, predictions, n_draws=1_000):
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(SEED)
    draws = {(a, b): [] for a, b in PAIRS}
    for _ in range(n_draws):
        index = rng.integers(len(y), size=len(y))
        sample = y[index]
        if len(np.unique(sample)) < 2:
            continue
        ap = {name: average_precision_score(sample, p[index]) for name, p in predictions.items()}
        for (a, b), values in draws.items():
            values.append(ap[a] - ap[b])
    return [
        {"model": a, "reference": b,
         "average_precision_delta": float(average_precision_score(y, predictions[a])
                                          - average_precision_score(y, predictions[b])),
         "ci95": np.quantile(values, [0.025, 0.975]).tolist() if values else None,
         "draws": len(values)}
        for (a, b), values in draws.items()
    ]


def summarize(result):
    print("## Eligibility sensitivity · non-PDQ validation only")
    print()
    print(f"Validation trials: {result['n_validation']} · "
          f"scikit-learn: {result['scikit_learn']} · fixed logistic C: 1.0")
    print()
    print("| Model | Training rows | Average precision | AUROC | Brier |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, row in result["models"].items():
        print(f"| {name} | {row['n_train']} | {row['average_precision']:.4f} | "
              f"{row['auroc']:.4f} | {row['brier']:.4f} |")
    print()
    print("| Comparison | Paired AP difference | 95% bootstrap interval |")
    print("| --- | ---: | --- |")
    for pair in result["paired"]:
        bounds = pair["ci95"]
        formatted = f"[{bounds[0]:+.4f}, {bounds[1]:+.4f}]" if bounds else "—"
        print(f"| {pair['model']} vs {pair['reference']} | "
              f"{pair['average_precision_delta']:+.4f} | {formatted} |")


def run(args, builder):
    trials = load_table(args.trials).reset_index(drop=True)
    verified = verify(trials, load_table(args.labels), args.cohort)
    trials["label"] = verified.label
    handoff = read_part_b(trials, args.eligibility, builder)
    flags = pd.to_numeric(handoff.elig_is_pdq, errors="coerce")
    if (not flags.isin([0, 1]).all() or handoff.elig_format.isna().any()
            or not np.array_equal(flags.eq(1).to_numpy(), handoff.elig_format.eq("pdq").to_numpy())):
        raise ValueError("Part B has an invalid or inconsistent PDQ flag")
    pdq = flags.eq(1).to_numpy()
    detected = trials.eligibility_text.map(lambda text: builder.parse(text)["format"] == "pdq")
    if not np.array_equal(detected.to_numpy(), pdq):
        raise ValueError("Part B's PDQ flags do not match the frozen trial text and parser")
    counts = {s: int(np.count_nonzero(trials.split.eq(s) & pdq)) for s in SPLITS}
    if args.cohort == "full" and counts != EXPECTED_PDQ:
        raise ValueError(f"Unexpected PDQ counts for the pinned handoffs: {counts}")

    train = trials.loc[trials.split.eq("train")]
    no_pdq_train = trials.loc[trials.split.eq("train") & ~pdq]
    validation = trials.loc[trials.split.eq("validation") & ~pdq]
    if any(pool.label.nunique() != 2 for pool in (train, no_pdq_train, validation)):
        raise ValueError("Training and common validation cohorts must have both labels")
    variants = {
        "design_all": (train, "design"),
        "raw_tfidf_all": (train, "raw"),
        "design_no_pdq": (no_pdq_train, "design"),
        "raw_tfidf_no_pdq": (no_pdq_train, "raw"),
        "part_b_content_no_pdq": (no_pdq_train, "part_b"),
    }
    scores, predictions, kept_fields = {}, {}, []
    y = validation.label.to_numpy()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (pool, variant) in variants.items():
        p, fields = predict_variant(pool, validation, variant, builder, args.output)
        if fields:
            kept_fields = fields
        predictions[name] = p
        scores[name] = {"n_train": len(pool), **metrics(y, p)}
    result = {
        "evaluation": "validation only; no test outcomes scored",
        "scikit_learn": sklearn.__version__,
        "part_b_source": args.part_b_commit,
        "pdq_by_split": counts,
        "n_validation": len(validation),
        "validation_success_rate": float(y.mean()),
        "validation_ids_sha256": hashlib.sha256("\n".join(sorted(validation.nctid)).encode()).hexdigest(),
        "part_b_features": kept_fields,
        "models": scores,
        "paired": paired_ap(y, predictions, args.bootstrap),
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    validation[["nctid", "label"]].assign(**predictions).to_csv(
        args.output / "validation_predictions.csv", index=False,
    )
    summarize(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--part-b-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=["full", "custom"], default="full")
    parser.add_argument("--bootstrap", type=int, default=1_000)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    try:
        import eligibility_features
        run(args, eligibility_features)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
