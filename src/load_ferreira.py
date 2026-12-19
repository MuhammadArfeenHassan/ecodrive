"""Loader for the Ferreira et al. (2017) driver-behaviour dataset.

Source: https://github.com/jair-jr/driverBehaviorDataset  (PLOS ONE 12(4): e0174959)

This dataset exists in this project as a **positive control**. The Mendeley result is
dominated by a session-constant offset in mean acceleration magnitude, which is a phone
mounting angle rather than a driving behaviour. That confound cannot be ruled out from
inside the Mendeley data, because its rash and safe recordings are whole separate
sessions. The question a second dataset answers is simple: given the same pipeline, is
there any dataset in which the dynamics features carry real signal?

This one is built so the Mendeley confound cannot occur:

  * The phone was fixed to the windscreen in a car mount and never moved or operated
    during collection, so mounting is constant across every label.
  * Aggressive and non-aggressive events are labelled **inside the same trip**, with
    start and end timestamps taken from synchronised video, so a session-level offset
    cannot separate the classes.
  * Signals are published in the earth frame ("_terra"), so orientation is already
    compensated.
  * There is a true nanosecond clock (`uptimeNanos`) and 0.0% duplicate rows at a
    steady 50.9 Hz, so neither of the two timeline defects that affected the Mendeley
    loader can arise here.

Labels are collapsed to a binary problem matching the Mendeley one: every
`*_agressiva` / `*_agressivo` event is `aggressive`, and `evento_nao_agressivo` is
`non_aggressive`.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

ACC_COLUMNS = ["acc_x", "acc_y", "acc_z"]
TARGET_HZ = 50.0          # at or below the measured 50.9 Hz, so nothing is invented
NON_AGGRESSIVE = "evento_nao_agressivo"


def _event_label(name: str) -> Optional[str]:
    name = name.strip()
    if name == NON_AGGRESSIVE:
        return "non_aggressive"
    if name.endswith("agressiva") or name.endswith("agressivo"):
        return "aggressive"
    return None          # bare "evento" rows carry no behaviour and are skipped


def load_events(root: str, target_hz: float = TARGET_HZ) -> pd.DataFrame:
    """Return one long dataframe of labelled event segments across all trips.

    Columns: t (seconds within the event), acc_x/_y/_z, label, group (trip_event id),
    trip. Only samples inside a labelled interval are returned: the unlabelled
    remainder of each trip has no ground truth and is not used.
    """
    root_path = Path(root)
    frames: List[pd.DataFrame] = []

    for trip_dir in sorted(p for p in root_path.iterdir() if p.is_dir()):
        acc_path, gt_path = trip_dir / "acelerometro_terra.csv", trip_dir / "groundTruth.csv"
        if not (acc_path.is_file() and gt_path.is_file()):
            continue
        trip = trip_dir.name

        acc = pd.read_csv(acc_path)
        gt = pd.read_csv(gt_path)
        gt.columns = [c.strip() for c in gt.columns]

        # Real clock: nanoseconds since phone boot, zeroed at the trip's first sample.
        up = acc["uptimeNanos"].to_numpy(dtype=np.int64)
        t = (up - up[0]) / 1e9
        xyz = acc[["x", "y", "z"]].to_numpy(dtype=float)

        kept = 0
        for i, row in gt.iterrows():
            label = _event_label(str(row["evento"]))
            if label is None:
                continue
            start, end = float(row["inicio"]), float(row["fim"])
            if not np.isfinite(start) or not np.isfinite(end) or end <= start:
                continue
            sel = (t >= start) & (t <= end)
            if sel.sum() < 2:
                continue

            seg_t, seg_xyz = t[sel], xyz[sel]
            grid = np.arange(seg_t[0], seg_t[-1], 1.0 / target_hz)
            if grid.size < 2:
                continue
            out = {"t": grid}
            for j, c in enumerate(ACC_COLUMNS):
                out[c] = np.interp(grid, seg_t, seg_xyz[:, j])
            seg = pd.DataFrame(out)
            seg["label"] = label
            seg["group"] = f"{trip}_{i}"      # window within one event only
            seg["trip"] = trip
            frames.append(seg)
            kept += 1

        print(f"  trip {trip}: {len(acc):,} samples, {kept} labelled events")

    if not frames:
        raise FileNotFoundError(f"No usable trips under {root}")
    return pd.concat(frames, ignore_index=True)
