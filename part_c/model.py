"""Train, evaluate and run Phase II trial outcome models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc, average_precision_score, brier_score_loss, log_loss,
    precision_recall_curve, roc_auc_score,
)

SEED = 520
SPLITS = ("train", "validation", "test")
FULL_COUNTS = dict(zip(SPLITS, (4005, 446, 1654)))
SAMPLE_COUNTS = dict(zip(SPLITS, (33, 6, 14)))
KEYS = ["nctid", "label", "split"]
BASIC_FIELDS = ("conditions_json", "sponsor_class")
DESIGN_FIELDS = ("allocation", "masking", "intervention_model", "primary_purpose", "arms_json")
TEXT_FIELD = "eligibility_text"
FEATURE_SETS = {
    "lr_basic": "basic",
    "lr_design": "design",
    "lr_text": "text",
    "xgboost_design": "design",
}
COMPARISONS = (
    ("lr_basic", "constant"),
    ("lr_design", "lr_basic"),
    ("lr_text", "lr_design"),
    ("xgboost_design", "lr_design"),
)


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={"nctid": str})
    raise ValueError(f"Expected a .parquet or .csv file, got {path}")


def checked_keys(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if not set(KEYS).issubset(frame.columns):
        raise ValueError(f"{source} is missing columns: {sorted(set(KEYS) - set(frame.columns))}")
    keys = frame[KEYS].copy()
    if not keys.nctid.astype("string").str.fullmatch(r"NCT\d{8}", na=False).all():
        raise ValueError(f"{source} contains an invalid NCT ID")
    if keys.nctid.duplicated().any():
        raise ValueError(f"{source} has duplicate NCT IDs")
    labels = pd.to_numeric(keys.label, errors="coerce")
    if not labels.isin([0, 1]).all() or not keys.split.isin(SPLITS).all():
        raise ValueError(f"{source} has missing or invalid labels or splits")
    keys["label"] = labels.astype(int)
    return keys.reset_index(drop=True)


def verify(trials, labels, cohort):
    observed = checked_keys(trials, "trial table")
    expected = checked_keys(labels, "TOP label table")
    left, right = (x.set_index("nctid").sort_index() for x in (observed, expected))
    if set(left.index) != set(right.index):
        raise ValueError(f"Trial and TOP IDs differ: {len(set(left.index) - set(right.index))} "
                         f"extra, {len(set(right.index) - set(left.index))} missing")
    if not np.array_equal(left.to_numpy(), right.to_numpy()):
        raise ValueError("At least one trial label or split differs from the TOP label table")
    if "top_phase" in trials and "phase" in labels:
        a = trials.set_index("nctid").top_phase.reindex(left.index)
        b = labels.set_index("nctid").phase.reindex(left.index)
        if a.isna().any() or b.isna().any() or not np.array_equal(a.to_numpy(), b.to_numpy()):
            raise ValueError("TOP phase values differ between the trial and label tables")
    counts = observed.split.value_counts().to_dict()
    wanted = {"full": FULL_COUNTS, "sample": SAMPLE_COUNTS}.get(cohort)
    if (wanted is not None and counts != wanted) or set(counts) != set(SPLITS):
        raise ValueError(f"Unexpected split counts: {counts}, expected {wanted or SPLITS}")
    for split in SPLITS:
        if observed.loc[observed.split.eq(split), "label"].nunique() != 2:
            raise ValueError(f"{split} must include both outcome classes")
    return observed


def get_fields(feature_set):
    return (BASIC_FIELDS + (DESIGN_FIELDS if feature_set != "basic" else ())
            + ((TEXT_FIELD,) if feature_set == "text" else ()))


def json_list(value, field):
    if pd.isna(value):
        return None
    try:
        data = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {field}") from exc
    if data is not None and not isinstance(data, list):
        raise ValueError(f"{field} should contain a JSON list")
    return data


def category(value):
    return "__missing__" if pd.isna(value) or not str(value).strip() else str(value).strip().casefold()


def structured_rows(frame, feature_set):
    columns = [c for c in get_fields(feature_set) if c != TEXT_FIELD]
    for values in frame.loc[:, columns].itertuples(index=False, name=None):
        source = dict(zip(columns, values))
        conditions = json_list(source["conditions_json"], "conditions_json") or []
        row = {"sponsor_class": category(source["sponsor_class"])}
        for condition in conditions:
            if isinstance(condition, str) and condition.strip():
                row["condition=" + " ".join(condition.casefold().split())] = 1.0
        if not any(k.startswith("condition=") for k in row):
            row["condition=__missing__"] = 1.0
        if feature_set != "basic":
            for name in DESIGN_FIELDS[:-1]:
                row[name] = category(source[name])
            arms = json_list(source["arms_json"], "arms_json")
            row["arm_count"] = str(len(arms)) if arms is not None else "__missing__"
        yield row


def text_values(frame):
    return frame[TEXT_FIELD].fillna("").astype(str).tolist()


def matrices(frame, feature_set, vectorizer=None, text_encoder=None):
    missing = set(get_fields(feature_set)) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model inputs: {sorted(missing)}")
    fitting = vectorizer is None
    records = structured_rows(frame, feature_set)
    if fitting:
        vectorizer = DictVectorizer(dtype=np.float32)
        structured = vectorizer.fit_transform(records)
    else:
        structured = vectorizer.transform(records)
    if feature_set != "text":
        return structured, vectorizer, None
    if fitting:
        text_encoder = TfidfVectorizer(
            min_df=2, max_features=15_000, ngram_range=(1, 2),
            sublinear_tf=True, dtype=np.float32,
        )
        text = text_encoder.fit_transform(text_values(frame))
    else:
        text = text_encoder.transform(text_values(frame))
    return hstack((structured, text), format="csr"), vectorizer, text_encoder


def probabilities(model, matrix, dense=False):
    return model.predict_proba(matrix.toarray() if dense else matrix)[:, 1]


def metrics(y, p):
    precision, recall, _ = precision_recall_curve(y, p)
    return {
        "average_precision": float(average_precision_score(y, p)),
        "pr_auc_trapezoid": float(auc(recall, precision)),
        "auroc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def selection_key(row):
    return (-row["average_precision"], row["brier"])


def candidates(name):
    if name == "xgboost_design":
        from xgboost import XGBClassifier

        for depth in (2, 4):
            for trees in (150, 300):
                params = {"max_depth": depth, "n_estimators": trees, "learning_rate": 0.05}
                model = XGBClassifier(
                    **params, objective="binary:logistic", eval_metric="logloss",
                    tree_method="hist", random_state=SEED, n_jobs=2, min_child_weight=5,
                )
                yield model, params
    else:
        for c in (0.01, 0.1, 1.0, 10.0):
            params = {"C": c}
            yield LogisticRegression(**params, solver="liblinear", max_iter=2_000,
                                     random_state=SEED), params


def fit_candidates(name, training, training_y, validation, validation_y):
    tree = name == "xgboost_design"
    train_x = training.toarray() if tree else training
    valid_x = validation.toarray() if tree else validation
    scored = []
    best = None
    for model, params in candidates(name):
        model.fit(train_x, training_y)
        result = {"parameters": params, **metrics(validation_y, model.predict_proba(valid_x)[:, 1])}
        scored.append(result)
        if best is None or selection_key(result) < selection_key(best[1]):
            best = (model, result)
    return best[0], best[1], scored


def bootstraps(y, predictions, n):
    if n == 0:
        return []
    rng = np.random.default_rng(SEED)
    deltas = {(a, b): [] for a, b in COMPARISONS if {a, b} <= predictions.keys()}
    for _ in range(n):
        i = rng.integers(len(y), size=len(y))
        sample_y = y[i]
        if np.unique(sample_y).size < 2:
            continue
        ap = {k: average_precision_score(sample_y, v[i]) for k, v in predictions.items()}
        for (a, b), draws in deltas.items():
            draws.append(ap[a] - ap[b])
    return [
        {"model": a, "reference": b,
         "ap_difference": float(average_precision_score(y, predictions[a])
                                - average_precision_score(y, predictions[b])),
         "ci95": np.percentile(draws, [2.5, 97.5]).tolist() if draws else None,
         "valid_bootstrap_draws": len(draws)}
        for (a, b), draws in deltas.items()
    ]


def plots(y, predictions, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    ax, cal = axes
    ax.axhline(y.mean(), color="0.55", ls=":", label="Test prevalence")
    cal.plot([0, 1], [0, 1], color="0.55", ls=":", label="Perfect calibration")
    for name, p in predictions.items():
        precision, recall, _ = precision_recall_curve(y, p)
        ax.plot(recall, precision, label=name)
        observed, predicted = calibration_curve(y, p, n_bins=min(10, max(2, len(y) // 3)),
                                                strategy="quantile")
        cal.plot(predicted, observed, "o-", label=name)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision and recall", xlim=(0, 1), ylim=(0, 1.02))
    cal.set(xlabel="Mean predicted probability", ylabel="Observed success rate",
            title="Calibration", xlim=(0, 1), ylim=(0, 1))
    for axis in axes:
        axis.legend(fontsize=8)
    fig.savefig(folder / "evaluation.png", dpi=160)
    plt.close(fig)


def model_probability(artifact, trials):
    x, _, _ = matrices(trials, artifact["feature_set"], artifact["structured"], artifact["text"])
    return probabilities(artifact["model"], x, dense=artifact["name"] == "xgboost_design")


def train(args):
    trials = load_table(args.trials).reset_index(drop=True)
    keys = verify(trials, load_table(args.labels), args.cohort)
    sets = {split: keys.split.eq(split).to_numpy() for split in SPLITS}
    ys = {split: keys.loc[i, "label"].to_numpy() for split, i in sets.items()}
    frames = {split: trials.loc[i] for split, i in sets.items()}
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for name, group in FEATURE_SETS.items():
        if args.skip_xgboost and name == "xgboost_design":
            continue
        x_train, structured, text = matrices(frames["train"], group)
        x_valid, _, _ = matrices(frames["validation"], group, structured, text)
        model, result, scored = fit_candidates(name, x_train, ys["train"], x_valid, ys["validation"])
        artifact = {"name": name, "feature_set": group, "model": model,
                    "structured": structured, "text": text}
        chosen[name] = (artifact, result, scored)

    # Freeze every configuration and the demo model before producing any test predictions.
    demo = min(chosen, key=lambda name: selection_key(chosen[name][1]))
    constant = float(ys["train"].mean())
    predictions = {"constant": np.full(len(ys["test"]), constant)}
    summaries = {"constant": {
        "validation": metrics(ys["validation"], np.full(len(ys["validation"]), constant)),
        "test": metrics(ys["test"], predictions["constant"]),
    }}
    for name, (artifact, result, scored) in chosen.items():
        p = model_probability(artifact, frames["test"])
        predictions[name] = p
        summaries[name] = {"feature_set": artifact["feature_set"], "validation": result,
                           "validation_candidates": scored, "test": metrics(ys["test"], p)}
    table = keys.loc[sets["test"], ["nctid", "label"]].copy()
    for name, p in predictions.items():
        table[name] = p
    table.to_csv(folder / "test_predictions.csv", index=False)

    # Save one example in each error direction, where present, using a fixed 0.5 threshold.
    errors = table[["nctid", "label", demo]].rename(columns={demo: "probability"})
    false_positive = errors.loc[errors.label.eq(0) & errors.probability.ge(0.5)]
    false_negative = errors.loc[errors.label.eq(1) & errors.probability.lt(0.5)]
    pd.concat((false_positive.nlargest(1, "probability"),
               false_negative.nsmallest(1, "probability"))).to_csv(folder / "error_examples.csv", index=False)
    plots(ys["test"], predictions, folder)
    joblib.dump(chosen[demo][0], folder / "model.joblib", compress=3)
    joblib.dump(chosen["lr_design"][0], folder / "design_model.joblib", compress=3)
    demo_id = min(table.nctid)
    summary = {
        "cohort": args.cohort,
        "evaluation": "retrospective, current registry records",
        "target": "TOP trial outcome label",
        "split_counts": {s: len(ys[s]) for s in SPLITS},
        "split_success_rates": {s: float(ys[s].mean()) for s in SPLITS},
        "features": {k: get_fields(k) for k in ("basic", "design", "text")},
        "selection": "highest validation average precision, then lowest validation Brier score",
        "models": summaries,
        "paired_test_ap_differences": bootstraps(ys["test"], predictions, args.bootstrap),
        "saved_model": demo,
        "demo_trial": demo_id,
    }
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("cohort", "split_counts", "saved_model", "demo_trial")}, indent=2))


def load_model(path):
    # Only load an artifact produced by this project or from another trusted source.
    return joblib.load(path)


def predict(args):
    trials = load_table(args.trials)
    row = trials.loc[trials.nctid.eq(args.nctid.upper())]
    if len(row) != 1:
        raise ValueError(f"Expected exactly one record for {args.nctid}; found {len(row)}")
    artifact = load_model(args.model)
    print(json.dumps({"nctid": row.nctid.iloc[0], "model": artifact["name"],
                      "top_success_probability": float(model_probability(artifact, row)[0])}))


def compare_history(args):
    artifact = load_model(args.model)
    frame = load_table(args.pairs)
    required = {"nctid", "snapshot", *get_fields(artifact["feature_set"])}
    if not required <= set(frame.columns):
        raise ValueError(f"Missing historical inputs: {sorted(required - set(frame.columns))}")
    if (frame.empty or not frame.nctid.astype("string").str.fullmatch(r"NCT\d{8}", na=False).all()
            or not frame.snapshot.isin(("launch", "current")).all()
            or frame.duplicated(["nctid", "snapshot"]).any()
            or not frame.groupby("nctid").size().eq(2).all()):
        raise ValueError("Supply one verified launch row and one current row per NCT ID")
    frame["probability"] = model_probability(artifact, frame)
    result = frame.pivot(index="nctid", columns="snapshot", values="probability")
    result["change_current_minus_launch"] = result["current"] - result["launch"]
    result.to_csv(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--trials", type=Path, required=True)
    training.add_argument("--labels", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--cohort", choices=["sample", "full", "custom"], required=True)
    training.add_argument("--bootstrap", type=int, default=1_000)
    training.add_argument("--skip-xgboost", action="store_true", help="Optional logistic-only smoke run")
    scoring = sub.add_parser("predict")
    scoring.add_argument("--trials", type=Path, required=True)
    scoring.add_argument("--model", type=Path, required=True)
    scoring.add_argument("--nctid", required=True)
    history = sub.add_parser("compare-history")
    history.add_argument("--pairs", type=Path, required=True)
    history.add_argument("--model", type=Path, required=True)
    history.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    if args.command == "train" and args.cohort == "sample" and args.bootstrap == 1_000:
        args.bootstrap = 0
    try:
        {"train": train, "predict": predict, "compare-history": compare_history}[args.command](args)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
