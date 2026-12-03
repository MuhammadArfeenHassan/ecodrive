"""Corrected loader for the Mendeley smartphone driving sessions.

The original loader in load_mendeley.py treated every row of the CSV as a distinct
sample at 100 Hz. That is wrong, and the error was large enough to invalidate the
window-level results reported at the midterm:

  * 91 to 94 percent of consecutive rows are byte-identical in X, Y and Z. Every session
    holds only about 6,300 distinct readings no matter how many rows the file has, so
    the logger is writing each reading roughly fifteen times.
  * Dividing distinct readings by the wall-clock span gives a true rate near 6.8 Hz
    (median across sessions), not 100 Hz.
  * Consequently a nominal "2 second" window held about 13 real readings spread over
    roughly 29 seconds of real driving, and because duplicates dominated it, almost
    every window had zero jerk and zero standard deviation. The features that were
    supposed to describe driving dynamics were identically zero, and what remained for
    the model to separate was each session's mean acceleration magnitude, which is a
    phone-placement offset rather than a driving behaviour.

This loader fixes all three: it drops consecutive duplicate readings, rebuilds the
timeline from the wall-clock column at the true rate, and resamples every session onto
one common grid so that a window means the same amount of driving everywhere.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

ACC_COLUMNS = ["acc_x", "acc_y", "acc_z"]
TARGET_HZ = 6.0          # at or below the slowest session's true rate, so nothing is invented


def _read_raw(path: Path, prefix: str) -> Optional[pd.DataFrame]:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path)
    if not {"X", "Y", "Z", "Timestamp"}.issubset(df.columns):
        return None

    xyz = df[["X", "Y", "Z"]].to_numpy(dtype=float)
    valid = ~np.isnan(xyz).any(axis=1)
    df, xyz = df[valid].reset_index(drop=True), xyz[valid]
    if len(df) < 2:
        return None

    # Keep only readings that differ from the one before: the repeats carry no
    # information and, left in, they flatten every within-window statistic to zero.
    keep = np.r_[True, ~(np.diff(xyz, axis=0) == 0).all(axis=1)]
    df, xyz = df[keep].reset_index(drop=True), xyz[keep]

    # Rebuild the clock. The Timestamp column cannot carry it on its own: its format is
    # not even consistent across sessions. Day-1R is minute-resolution
    # ("23-05-2020 13:17", 11 distinct values for a 16-minute recording) while Day-2R is
    # second-resolution ("2020-05-24 12:20:06", 83 distinct values across 485 s). Either
    # way the stamps are far sparser than the readings, so they cannot time individual
    # samples.
    #
    # What the column does give reliably is the session's total elapsed span, from its
    # first stamp to its last. The readings are therefore laid out uniformly across that
    # span. This assumes the logger sampled at a steady rate, which is what a fixed-rate
    # sensor poll does and what the roughly constant distinct-reading count per session
    # supports; it is an assumption and it is stated as one. The alternative, trusting
    # the sparse stamps, leaves multi-second gaps that resampling can only fill with
    # invented values.
    wall = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True, errors="coerce")
    if wall.isna().all():
        return None
    span = (wall.max() - wall.min()).total_seconds()
    if not np.isfinite(span) or span <= 0:
        return None
    t = np.linspace(0.0, span, len(df))

    out = pd.DataFrame({
        "t": t,
        f"{prefix}_x": xyz[:, 0],
        f"{prefix}_y": xyz[:, 1],
        f"{prefix}_z": xyz[:, 2],
    })
    return out.sort_values("t").drop_duplicates(subset="t").reset_index(drop=True)


def _resample(df: pd.DataFrame, columns: List[str], hz: float) -> pd.DataFrame:
    """Put a session onto a uniform grid so one rate applies to every session."""
    t = df["t"].to_numpy()
    if t.size < 2:
        return pd.DataFrame(columns=["t"] + columns)
    grid = np.arange(t[0], t[-1], 1.0 / hz)
    out = {"t": grid}
    for c in columns:
        out[c] = np.interp(grid, t, df[c].to_numpy())
    return pd.DataFrame(out)


def load_sessions(root: str, target_hz: float = TARGET_HZ,
                  min_duration_s: float = 60.0) -> pd.DataFrame:
    """Return one long dataframe of all labelled day sessions, correctly timed.

    Sessions shorter than min_duration_s are dropped: a few seconds of driving cannot
    support a window and would otherwise enter the evaluation as a near-empty group.
    """
    root_path = Path(root)
    frames: List[pd.DataFrame] = []
    for folder in sorted(root_path.glob("Day-*")):
        inner = folder / folder.name
        base = inner if inner.is_dir() else folder
        name = folder.name
        suffix = name.split("-")[-1][-1].upper()
        if suffix not in {"R", "S"}:
            continue

        acc = _read_raw(base / "Accelerometer.csv", "acc")
        if acc is None or acc.empty:
            print(f"  skipped {name}: no usable accelerometer data")
            continue

        duration = acc["t"].iloc[-1] - acc["t"].iloc[0]
        true_hz = len(acc) / duration if duration > 0 else float("nan")
        if duration < min_duration_s:
            print(f"  skipped {name}: only {duration:.0f} s of distinct readings")
            continue

        resampled = _resample(acc, ACC_COLUMNS, target_hz)
        resampled["label"] = "rash" if suffix == "R" else "safe"
        resampled["group"] = name
        resampled["day"] = int("".join(ch for ch in name.split("-")[1] if ch.isdigit()))
        frames.append(resampled)
        print(f"  {name}: {len(acc):,} distinct readings over {duration/60:.1f} min "
              f"(true {true_hz:.1f} Hz) -> {len(resampled):,} samples at {target_hz:g} Hz")

    if not frames:
        raise FileNotFoundError(f"No usable Day-* sessions under {root}")
    return pd.concat(frames, ignore_index=True)
