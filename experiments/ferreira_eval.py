"""Positive control: the same pipeline on the Ferreira et al. (2017) dataset.

Runs the identical windowing, feature extraction, model, baseline and ablation used on
the Mendeley data, with leave-one-trip-out in place of leave-one-day-out. The point of
interest is not the headline score but the **ablation**: on Mendeley, stripping the
absolute-level features drops the model to the majority floor, which is what showed the
result was a mounting artifact. If the dynamics-only arm clears the floor here, the
pipeline can detect real driving dynamics and the Mendeley failure is a property of that
dataset rather than of this code.

Usage:  python experiments/ferreira_eval.py <path-to-driverBehaviorDataset/data>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import (ThresholdBaseline, default_model, feature_columns,  # noqa: E402
                          leave_one_group_out)
from src.features import features_table  # noqa: E402
from src.load_ferreira import ACC_COLUMNS, TARGET_HZ, load_events  # noqa: E402
from src.windowing import WindowSpec, make_windows  # noqa: E402

WINDOW_S, OVERLAP = 2.0, 0.5     # events average ~3 s, so the Mendeley 10 s will not fit
POSITIVE = "aggressive"


def main(data_dir):
    print(f"Loading {data_dir}")
    raw = load_events(data_dir)

    # Window inside each event (group = event), so no window straddles a label change.
    windows = make_windows(raw, ACC_COLUMNS, "t", "label", "group",
                           WindowSpec(length_s=WINDOW_S, overlap=OVERLAP,
                                      min_fill=0.8, label_purity=0.9))
    table = features_table(windows, ACC_COLUMNS, TARGET_HZ)

    # Map each window back to its trip; the evaluation groups by trip, not by event.
    ev2trip = raw.drop_duplicates("group").set_index("group")["trip"].to_dict()
    table["trip"] = table["group"].map(ev2trip)

    counts = table.groupby(["trip", "label"]).size().unstack(fill_value=0)
    print(f"\n{len(table):,} windows of {WINDOW_S:g}s from "
          f"{table['group'].nunique()} events across {table['trip'].nunique()} trips")
    print(counts.to_string())
    n_pos = int((table["label"] == POSITIVE).sum())
    floor = max(n_pos, len(table) - n_pos) / len(table)
    print(f"majority-class share {floor:.3f}")

    grouped = table.drop(columns=["group"]).rename(columns={"trip": "group"})
    feats = feature_columns(grouped)

    # ---- headline comparison, leave-one-trip-out ----
    print("\n=== Window level, leave-one-trip-out ===")
    rows = []
    for name, model in [("gradient-boosted trees", default_model()),
                        ("threshold baseline", ThresholdBaseline(feature="mag_jerk_rms",
                                                                 positive_label=POSITIVE)),
                        ("majority class", "majority")]:
        if model == "majority":
            from sklearn.dummy import DummyClassifier
            model = DummyClassifier(strategy="most_frequent")
        res = leave_one_group_out(grouped, model)
        p = res["pooled"]
        folds = res["folds"]["macro_f1"].tolist()
        rows.append({"model": name, "macro_f1": round(p["macro_f1"], 3),
                     "accuracy": round(p["accuracy"], 3),
                     "mean_fold": round(float(np.mean(folds)), 3),
                     "fold_std": round(float(np.std(folds)), 3)})
        print(f"{name:26s} macro-F1 {p['macro_f1']:.3f}  acc {p['accuracy']:.3f}")

    # ---- the ablation that matters ----
    print("\n=== Ablation (the Mendeley comparison) ===")
    abl = {}

    def run(cols, name, key):
        sub = grouped[list(cols) + ["label", "group"]].copy()
        r = leave_one_group_out(sub, default_model())
        print(f"{name:44s} macro-F1 {r['pooled']['macro_f1']:.3f}  "
              f"acc {r['pooled']['accuracy']:.3f}")
        abl[key] = {"macro_f1": round(float(r["pooled"]["macro_f1"]), 3),
                    "accuracy": round(float(r["pooled"]["accuracy"]), 3),
                    "n_features": len(cols)}

    run(feats, "all 50 features", "all_50_features")
    run(["mag_mean"], "mag_mean ALONE (the Mendeley shortcut)", "mag_mean_alone")
    run(["mag_jerk_rms"], "mag_jerk_rms ALONE (true dynamics)", "mag_jerk_rms_alone")
    dyn = [c for c in feats if ("jerk" in c or "std" in c or "band" in c
                                or "iqr" in c or "range" in c)]
    run(dyn, f"dynamics only ({len(dyn)} feats, no means/levels)", "dynamics_only")
    # The floor that matters is the majority classifier's macro-F1, not its accuracy:
    # on an imbalanced set the latter is high and meaningless.
    abl["majority_floor"] = {"macro_f1": rows[-1]["macro_f1"],
                             "accuracy_share": round(float(floor), 3)}

    out = Path("results"); out.mkdir(exist_ok=True)
    summary = {"dataset": "Ferreira et al. 2017 (driverBehaviorDataset)",
               "window_s": WINDOW_S, "overlap": OVERLAP, "rate_hz": TARGET_HZ,
               "n_windows": int(len(table)), "n_events": int(table["group"].nunique()),
               "n_trips": int(table["trip"].nunique()),
               "n_aggressive_windows": n_pos,
               "n_non_aggressive_windows": int(len(table) - n_pos),
               "majority_share": round(float(floor), 3),
               "models": rows, "ablation": abl}
    (out / "ferreira_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(rows).to_csv(out / "ferreira_window_level.csv", index=False)
    print("\nSaved results/ferreira_summary.json and ferreira_window_level.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../ext/driverBehaviorDataset/data")
