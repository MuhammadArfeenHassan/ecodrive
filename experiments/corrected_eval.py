"""Re-run the evaluation on the corrected timeline, at window and trip level.

Reports the same leave-one-day-out protocol as the midterm, so the corrected numbers sit
directly against the ones they replace.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aggregate import longest_rash_run  # noqa: E402
from src.evaluate import ThresholdBaseline, default_model, feature_columns, leave_one_group_out  # noqa: E402
from src.features import features_table  # noqa: E402
from src.load_corrected import ACC_COLUMNS, TARGET_HZ, load_sessions  # noqa: E402
from src.windowing import WindowSpec, make_windows  # noqa: E402
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, f1_score

WINDOW_S = 10.0      # ~60 samples at 6 Hz: enough for jerk and spectral features
OVERLAP = 0.5
THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]


def main(data_dir="data", out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    print("=== Loading with corrected timeline ===")
    raw = load_sessions(data_dir)

    windows = make_windows(raw, ACC_COLUMNS, "t", "label", "group",
                           WindowSpec(length_s=WINDOW_S, overlap=OVERLAP,
                                      min_fill=0.8, label_purity=0.9))
    table = features_table(windows, ACC_COLUMNS, TARGET_HZ)
    table["day"] = table["group"].str.extract(r"Day-(\d+)")[0].astype(int)
    features = feature_columns(table.drop(columns=["day"]))
    print(f"\n{len(table)} windows of {WINDOW_S:g} s, {len(features)} features")
    print(table.groupby(["day", "label"]).size().unstack(fill_value=0).to_string())

    # Sanity check that the features are no longer degenerate.
    nonzero = (table[features].std() > 1e-9).sum()
    print(f"\nFeatures with non-zero variance: {nonzero}/{len(features)} "
          f"(before the fix, jerk and std features were identically zero)")

    # ---- window level, grouped by day ----
    grouped = table.rename(columns={"group": "session"}).copy()
    grouped["group"] = grouped["day"]
    rows = []
    for name, model in [("Gradient-boosted trees", default_model()),
                        ("Fixed-threshold baseline", ThresholdBaseline()),
                        ("Majority class", DummyClassifier(strategy="most_frequent"))]:
        res = leave_one_group_out(grouped.drop(columns=["session", "day"]), model)
        if not res["pooled"]:
            continue
        folds = res["folds"]
        rows.append({"Model": name,
                     "Pooled accuracy": res["pooled"]["accuracy"],
                     "Pooled macro-F1": res["pooled"]["macro_f1"],
                     "Mean fold macro-F1": folds["macro_f1"].mean(),
                     "Fold std": folds["macro_f1"].std()})
    window_table = pd.DataFrame(rows)
    print("\n=== Window level, leave-one-day-out ===")
    print(window_table.round(3).to_string(index=False))
    window_table.to_csv(os.path.join(out_dir, "corrected_window_level.csv"), index=False)

    # ---- trip level ----
    trip_rows = []
    for day in sorted(table["day"].unique()):
        train = table[table["day"] != day]
        held = table[table["day"] == day]
        if train["label"].nunique() < 2 or held.empty:
            continue
        model = default_model()
        model.fit(train[features], train["label"])
        for session, chunk in held.groupby("group"):
            preds = model.predict(chunk[features])
            run = longest_rash_run(preds, window_seconds=WINDOW_S, overlap=OVERLAP)
            trip_rows.append({"session": session, "day": day,
                              "true_label": chunk["label"].iloc[0],
                              "n_windows": len(chunk),
                              "rash_fraction": float((preds == "rash").mean()),
                              "longest_run_s": run["duration_s"]})
    trips = pd.DataFrame(trip_rows).sort_values("session")
    print("\n=== Trip level, each day's model trained without that day ===")
    print(trips.round(4).to_string(index=False))
    trips.to_csv(os.path.join(out_dir, "corrected_trip_sessions.csv"), index=False)

    sweep = []
    truth = trips["true_label"] == "rash"
    for thr in THRESHOLDS:
        flagged = trips["rash_fraction"] >= thr
        tp = int((flagged & truth).sum()); fp = int((flagged & ~truth).sum())
        tn = int((~flagged & ~truth).sum())
        sweep.append({"threshold": thr, "correct": f"{tp+tn}/{len(trips)}",
                      "rash_caught": f"{tp}/{int(truth.sum())}",
                      "safe_flagged": f"{fp}/{int((~truth).sum())}",
                      "accuracy": (tp + tn) / len(trips)})
    sweep_df = pd.DataFrame(sweep)
    print("\n=== Trip decision as the flag threshold varies ===")
    print(sweep_df.round(3).to_string(index=False))
    sweep_df.to_csv(os.path.join(out_dir, "corrected_trip_sweep.csv"), index=False)

    rash_r = trips[truth]["rash_fraction"]; safe_r = trips[~truth]["rash_fraction"]
    print(f"\nRash trips rash-fraction: {rash_r.min():.3f} to {rash_r.max():.3f}")
    print(f"Safe trips rash-fraction: {safe_r.min():.3f} to {safe_r.max():.3f}")
    separable = rash_r.min() > safe_r.max()
    print("Trip-level separation:", "clean" if separable else "overlapping")

    with open(os.path.join(out_dir, "corrected_summary.json"), "w") as f:
        json.dump({"window_level": window_table.to_dict("records"),
                   "trips": trip_rows, "sweep": sweep,
                   "n_windows": int(len(table)), "window_s": WINDOW_S,
                   "target_hz": TARGET_HZ,
                   "nonzero_features": int(nonzero), "n_features": len(features),
                   "separable": bool(separable)}, f, indent=2, default=float)
    print(f"\nSaved {out_dir}/corrected_*.csv and corrected_summary.json")


if __name__ == "__main__":
    main()
