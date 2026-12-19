"""Per-class results with support, and the pooled confusion matrix.

The window-level summary reports macro-F1 and accuracy, which say nothing about which
class the model is failing on. This script re-runs the same leave-one-day-out protocol,
keeps every held-out prediction, and writes the per-class precision/recall/F1 with the
number of test windows each class contributes.

Writes results/per_class_window.csv, results/confusion_window.csv and
results/window_predictions.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import default_model, feature_columns  # noqa: E402
from src.features import features_table  # noqa: E402
from src.load_corrected import ACC_COLUMNS, TARGET_HZ, load_sessions  # noqa: E402
from src.windowing import WindowSpec, make_windows  # noqa: E402

WINDOW_S, OVERLAP = 10.0, 0.5
LABELS = ["rash", "safe"]


def main(data_dir="data", out_dir="results"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    raw = load_sessions(data_dir)
    windows = make_windows(raw, ACC_COLUMNS, "t", "label", "group",
                           WindowSpec(length_s=WINDOW_S, overlap=OVERLAP,
                                      min_fill=0.8, label_purity=0.9))
    table = features_table(windows, ACC_COLUMNS, TARGET_HZ)

    table["day"] = table["group"].str.extract(r"Day-(\d+)")[0].astype(int)
    feats = feature_columns(table.drop(columns=["day"]))
    X, y = table[feats], table["label"].to_numpy()
    groups = table["day"].to_numpy()

    rows = []
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        if len(np.unique(y[train_idx])) < 2:
            # A fold whose training half holds one class cannot produce a model.
            continue
        est = clone(default_model())
        est.fit(X.iloc[train_idx], y[train_idx])
        pred = est.predict(X.iloc[test_idx])
        for i, p in zip(test_idx, pred):
            rows.append({"day": int(groups[i]), "group": table["group"].iloc[i],
                         "true": y[i], "pred": p})

    preds = pd.DataFrame(rows)
    preds.to_csv(out / "window_predictions.csv", index=False)

    rep = classification_report(preds["true"], preds["pred"], labels=LABELS,
                                output_dict=True, zero_division=0)
    per_class = pd.DataFrame([
        {"class": c, "precision": round(rep[c]["precision"], 3),
         "recall": round(rep[c]["recall"], 3), "f1": round(rep[c]["f1-score"], 3),
         "support (test windows)": int(rep[c]["support"])}
        for c in LABELS
    ])
    per_class.to_csv(out / "per_class_window.csv", index=False)

    cm = confusion_matrix(preds["true"], preds["pred"], labels=LABELS)
    cm_df = pd.DataFrame(cm, index=[f"true {c}" for c in LABELS],
                         columns=[f"pred {c}" for c in LABELS])
    cm_df.to_csv(out / "confusion_window.csv")

    print(per_class.to_string(index=False))
    print()
    print(cm_df.to_string())
    print(f"\ntotal held-out windows: {len(preds):,}")
    print(f"macro-F1 {rep['macro avg']['f1-score']:.3f}   accuracy {rep['accuracy']:.3f}")
    print(f"\nSaved per_class_window.csv, confusion_window.csv, window_predictions.csv")


if __name__ == "__main__":
    main()
