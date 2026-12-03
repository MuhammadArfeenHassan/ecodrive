"""Leave-one-day-out evaluation at the level the dispatcher actually sees.

The Week 9 results were per two-second window. But nobody acts on a window: the system's
real output is one decision per trip. This runs the same leave-one-day-out protocol and
scores the trip decision, which is a harder and more honest test, and sweeps the
aggregation threshold because that threshold is a design choice the window-level numbers
say nothing about.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aggregate import TripPolicy, longest_rash_run, summarize_trip  # noqa: E402
from src.evaluate import default_model, feature_columns  # noqa: E402
from src.features import features_table  # noqa: E402
from src.load_mendeley import ACC_COLUMNS, load_sessions  # noqa: E402
from src.windowing import WindowSpec, make_windows  # noqa: E402

RATE_HZ, WINDOW_S, OVERLAP = 100.0, 2.0, 0.5
THRESHOLDS = [0.02, 0.05, 0.10, 0.15, 0.25, 0.40]


def main(data_dir="data", out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    raw = load_sessions(data_dir)
    windows = make_windows(raw, ACC_COLUMNS, "t", "label", "group",
                           WindowSpec(length_s=WINDOW_S, overlap=OVERLAP))
    table = features_table(windows, ACC_COLUMNS, RATE_HZ)
    table["day"] = table["group"].str.extract(r"Day-(\d+)")[0].astype(int)
    features = feature_columns(table.drop(columns=["day"]))

    rows = []
    for day in sorted(table["day"].unique()):
        train = table[table["day"] != day]
        held = table[table["day"] == day]
        if train["label"].nunique() < 2 or held.empty:
            continue
        model = default_model()
        model.fit(train[features], train["label"])
        for session, chunk in held.groupby("group"):
            preds = model.predict(chunk[features])
            fraction = float((preds == "rash").mean())
            run = longest_rash_run(preds, window_seconds=WINDOW_S, overlap=OVERLAP)
            rows.append({
                'session': session,
                'day': day,
                'true_label': chunk["label"].iloc[0],
                'n_windows': len(chunk),
                'rash_fraction': fraction,
                'longest_run_s': run['duration_s'],
            })

    trips = pd.DataFrame(rows).sort_values('session')
    print("\n=== Per-session rash fraction, each day's model trained without that day ===")
    print(trips.round(4).to_string(index=False))

    # The threshold is the whole decision rule, so it is swept rather than assumed.
    print("\n=== Trip-level decisions as the flag threshold varies ===")
    sweep = []
    for thr in THRESHOLDS:
        flagged = trips['rash_fraction'] >= thr
        truth = trips['true_label'] == 'rash'
        tp = int((flagged & truth).sum())
        fp = int((flagged & ~truth).sum())
        fn = int((~flagged & truth).sum())
        tn = int((~flagged & ~truth).sum())
        correct = tp + tn
        sweep.append({'threshold': thr, 'correct': f"{correct}/{len(trips)}",
                      'rash_caught': f"{tp}/{int(truth.sum())}",
                      'safe_trips_flagged': f"{fp}/{int((~truth).sum())}",
                      'accuracy': correct / len(trips)})
    sweep_df = pd.DataFrame(sweep)
    print(sweep_df.round(3).to_string(index=False))

    trips.to_csv(os.path.join(out_dir, "trip_level_sessions.csv"), index=False)
    sweep_df.to_csv(os.path.join(out_dir, "trip_level_threshold_sweep.csv"), index=False)

    best = sweep_df.loc[sweep_df['accuracy'].idxmax()]
    print(f"\nBest threshold {best['threshold']}: {best['correct']} trips correct "
          f"({best['accuracy']:.0%}), catching {best['rash_caught']} rash trips")

    rash = trips[trips['true_label'] == 'rash']['rash_fraction']
    safe = trips[trips['true_label'] == 'safe']['rash_fraction']
    print(f"\nRash trips: rash-window fraction ranges {rash.min():.3f} to {rash.max():.3f}")
    print(f"Safe trips: rash-window fraction ranges {safe.min():.3f} to {safe.max():.3f}")
    print("Separable at the trip level only if those ranges do not overlap.")

    with open(os.path.join(out_dir, "trip_level_summary.json"), "w") as f:
        json.dump({'sessions': rows, 'sweep': sweep,
                   'rash_range': [float(rash.min()), float(rash.max())],
                   'safe_range': [float(safe.min()), float(safe.max())]},
                  f, indent=2, default=float)
    print(f"\nSaved {out_dir}/trip_level_*.csv and .json")


if __name__ == "__main__":
    main()
