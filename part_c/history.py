"""Score the matched historical and current design fields for audited trials."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from model import get_fields, load_model, load_table, model_probability, structured_rows


def sponsor_key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--launch", type=Path, required=True)
    ap.add_argument("--trials", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    launch = pd.read_csv(args.launch, keep_default_na=False)
    current = load_table(args.trials).set_index("nctid", verify_integrity=True)
    artifact = load_model(args.model)
    if artifact["name"] != "lr_design":
        ap.error("Use the saved logistic design model")
    if launch.nctid.duplicated().any():
        ap.error("Use at most one archived record per trial")
    scores = []
    for archive in launch.to_dict("records"):
        nct = archive["nctid"]
        current_row = current.loc[nct]
        out = {k: archive[k] for k in ("nctid", "snapshot_url", "posted_date", "start_date")}
        # A month-only start is treated conservatively as the first day of that month.
        earliest_start = archive["start_date"]
        if len(earliest_start) == 7:
            earliest_start += "-01"
        reason = None
        if current_row["split"] != "test":
            reason = "Trial is outside the held-out split"
        elif str(current_row["start_date"]) != archive["start_date"]:
            reason = "Current start date does not match audited start date"
        elif pd.Timestamp(archive["posted_date"]) > pd.Timestamp(earliest_start):
            reason = "Archived posting does not clearly precede trial start"
        elif sponsor_key(archive["sponsor_at_launch"]) != sponsor_key(current_row["sponsor"]):
            reason = "Sponsor identity is not consistent across versions"
        if reason:
            scores.append({**out, "scored": False, "note": reason})
            continue

        approved = list(get_fields("design"))
        historic = {k: archive[k] for k in approved if k not in ("sponsor_class", "arms_json")}
        historic["sponsor_class"] = current_row["sponsor_class"]
        historic["arms_json"] = json.dumps([{}] * archive["arm_count"])
        pair = pd.DataFrame([historic, current_row[approved].to_dict()], columns=approved)
        a, b = map(float, model_probability(artifact, pair))
        old, new = tuple(structured_rows(pair, "design"))
        changes = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        scores.append({**out, "scored": True, "launch_probability": a, "current_probability": b,
                       "change_percentage_points": 100 * (b - a),
                       "changed_model_fields": ", ".join(changes)})
    result = pd.DataFrame(scores)
    result.to_csv(args.output, index=False)
    n = int(result.scored.sum())
    if not n:
        ap.error("None of the historical records could be matched safely")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
