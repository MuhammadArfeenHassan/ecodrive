"""End-to-end demo: one raw recording in, a dispatcher decision out.

This is the system as it would run on the device, with one honest substitution: the
phone is replaced by this laptop, and the recording is replayed from file rather than
read live from the sensor. Everything downstream of that point is the real pipeline.

It also measures the two resource numbers the proposal committed to: the model's size on
disk and the time taken to turn one two-second window of raw signal into a label.

    python3 experiments/deploy_demo.py --holdout 4
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aggregate import TripPolicy, format_dispatcher_line, longest_rash_run, summarize_trip  # noqa: E402
from src.evaluate import default_model, feature_columns  # noqa: E402
from src.features import features_table  # noqa: E402
from src.load_corrected import ACC_COLUMNS, TARGET_HZ, load_sessions  # noqa: E402
from src.windowing import WindowSpec, make_windows  # noqa: E402

RATE_HZ = 6.0
WINDOW_S = 10.0
OVERLAP = 0.5

# Targets committed to in the project proposal.
TARGET_SIZE_MB = 1.0
TARGET_LATENCY_MS = 50.0


def build_table(raw, columns):
    windows = make_windows(raw, columns, "t", "label", "group",
                           WindowSpec(length_s=WINDOW_S, overlap=OVERLAP))
    table = features_table(windows, columns, TARGET_HZ)
    table["day"] = table["group"].str.extract(r"Day-(\d+)")[0].astype(int)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--holdout", type=int, default=1,
                        help="day number held out of training and used for the demo")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=== 1. Load raw recordings ===")
    raw = load_sessions(args.data)

    print("\n=== 2. Window and extract features ===")
    table = build_table(raw, ACC_COLUMNS)
    features = feature_columns(table.drop(columns=["day"]))
    print(f"{len(table)} windows, {len(features)} features each")

    train = table[table["day"] != args.holdout]
    held = table[table["day"] == args.holdout]
    if held.empty:
        raise SystemExit(f"Day {args.holdout} produced no windows")
    print(f"Training on days {sorted(train['day'].unique())}, "
          f"holding out day {args.holdout} ({len(held)} windows)")

    print("\n=== 3. Train the on-device model (day held out) ===")
    model = default_model()
    t0 = time.perf_counter()
    model.fit(train[features], train["label"])
    print(f"Trained in {time.perf_counter() - t0:.1f} s")

    # ---- resource cost, measured against the proposal's targets ----
    print("\n=== 4. Resource cost ===")
    import joblib
    model_path = os.path.join(args.out, "model_rash_safe.joblib")
    joblib.dump(model, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 ** 2)

    # Latency is measured per window over the whole inference path a device would run:
    # feature extraction from raw samples plus the model's prediction. Timing predict()
    # alone would flatter the system by leaving out the part that touches raw signal.
    sample = held.head(200)
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        model.predict(sample[features])
    predict_ms = 1000.0 * (time.perf_counter() - t0) / (reps * len(sample))

    raw_held = raw[raw["group"].str.contains(f"Day-{args.holdout}")]
    t0 = time.perf_counter()
    feat_windows = make_windows(raw_held, ACC_COLUMNS, "t", "label", "group",
                                WindowSpec(length_s=WINDOW_S, overlap=OVERLAP))
    _ = features_table(feat_windows, ACC_COLUMNS, TARGET_HZ)
    feature_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(feat_windows))
    total_ms = feature_ms + predict_ms

    print(f"Model size:            {size_mb:.3f} MB   (target < {TARGET_SIZE_MB} MB)  "
          f"{'MET' if size_mb < TARGET_SIZE_MB else 'MISSED'}")
    print(f"Feature extraction:    {feature_ms:.3f} ms/window")
    print(f"Model prediction:      {predict_ms:.3f} ms/window")
    print(f"Total inference:       {total_ms:.3f} ms/window  "
          f"(target < {TARGET_LATENCY_MS} ms)  "
          f"{'MET' if total_ms < TARGET_LATENCY_MS else 'MISSED'}")
    print(f"Real-time headroom:    one {WINDOW_S:g} s window arrives every "
          f"{WINDOW_S * (1 - OVERLAP):g} s; inference uses "
          f"{100 * total_ms / (1000 * WINDOW_S * (1 - OVERLAP)):.2f}% of that budget")

    # ---- the action ----
    print(f"\n=== 5. Predict and aggregate: day {args.holdout}, per session ===")
    policy = TripPolicy()
    lines, trip_rows = [], []
    for session, chunk in held.groupby("group"):
        preds = model.predict(chunk[features])
        summary = summarize_trip(preds, policy, window_seconds=WINDOW_S, overlap=OVERLAP)
        run = longest_rash_run(preds, window_seconds=WINDOW_S, overlap=OVERLAP)
        truth = chunk["label"].iloc[0]
        line = format_dispatcher_line(session, summary, run)
        lines.append(f"{line}\n    ground truth: {truth}")
        trip_rows.append({'session': session, 'true_label': truth, **summary,
                          'longest_run_s': run['duration_s']})
        print(line)
        print(f"    ground truth: {truth}")

    trips = pd.DataFrame(trip_rows)
    trips.to_csv(os.path.join(args.out, "trip_summaries.csv"), index=False)

    # Did the trip-level decision match the trip-level truth?
    correct = sum((r['decision'].startswith('FLAG')) == (r['true_label'] == 'rash')
                  for r in trip_rows)
    print(f"\nTrip-level decisions correct: {correct}/{len(trip_rows)}")

    with open(os.path.join(args.out, "demo_report.json"), "w") as f:
        json.dump({
            'holdout_day': args.holdout,
            'n_windows_total': int(len(table)),
            'n_windows_heldout': int(len(held)),
            'model_size_mb': size_mb,
            'target_size_mb': TARGET_SIZE_MB,
            'feature_ms_per_window': feature_ms,
            'predict_ms_per_window': predict_ms,
            'total_ms_per_window': total_ms,
            'target_latency_ms': TARGET_LATENCY_MS,
            'trips': trip_rows,
            'trip_decisions_correct': correct,
        }, f, indent=2, default=float)
    print(f"\nSaved {args.out}/demo_report.json and {args.out}/trip_summaries.csv")


if __name__ == "__main__":
    main()
