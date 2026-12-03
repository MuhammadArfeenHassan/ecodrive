"""Turn per-window predictions into the one thing a dispatcher actually sees.

This is the layer the proposal called "wisdom": the model emits a label every two
seconds, but nobody wants 1,300 labels. A trip is summarised as the fraction of its
windows classified rash, and it is flagged for review only when that fraction crosses a
threshold, so a single misread window cannot raise an alert.
"""

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class TripPolicy:
    """How window labels become a decision.

    flag_fraction: share of rash windows above which the trip is flagged.
    min_windows:   a trip shorter than this is reported as inconclusive rather than
                   judged, because a handful of windows is not evidence either way.
    """

    # 0.10 chosen from the threshold sweep in experiments/corrected_eval.py, not by hand:
    # it catches 3 of 4 rash trips at the cost of 2 false alarms across 7 safe trips.
    # Raising it to 0.20 removes both false alarms but drops rash recall to 1 of 4, which
    # is the wrong trade for a system whose only action is to queue a trip for review.
    flag_fraction: float = 0.10
    min_windows: int = 30


def summarize_trip(window_labels: Sequence[str],
                   policy: TripPolicy = TripPolicy(),
                   positive: str = "rash",
                   window_seconds: float = 2.0,
                   overlap: float = 0.5) -> Dict:
    """Aggregate one trip's window labels into a summary and a decision."""
    labels = np.asarray(window_labels)
    n = labels.size
    n_positive = int((labels == positive).sum())
    fraction = n_positive / n if n else 0.0

    # Windows overlap by 50%, so each one advances the clock by only half its length.
    # Multiplying window count by window length would otherwise double the trip duration.
    step = window_seconds * (1.0 - overlap)
    duration_s = (n - 1) * step + window_seconds if n else 0.0

    if n < policy.min_windows:
        decision = "inconclusive (trip too short)"
    elif fraction >= policy.flag_fraction:
        decision = "FLAG for coaching review"
    else:
        decision = "no action"

    return {
        'n_windows': n,
        'n_rash_windows': n_positive,
        'rash_fraction': fraction,
        'duration_s': duration_s,
        'decision': decision,
        'threshold': policy.flag_fraction,
    }


def longest_rash_run(window_labels: Sequence[str], positive: str = "rash",
                     window_seconds: float = 2.0, overlap: float = 0.5) -> Dict:
    """The longest unbroken stretch of rash windows, which is what a coach would look at.

    A trip that is 25 percent rash scattered evenly is a different conversation from one
    with a single sustained episode, so the summary carries both.
    """
    labels = np.asarray(window_labels)
    best_len, best_start, run_len, run_start = 0, 0, 0, 0
    for i, lab in enumerate(labels):
        if lab == positive:
            if run_len == 0:
                run_start = i
            run_len += 1
            if run_len > best_len:
                best_len, best_start = run_len, run_start
        else:
            run_len = 0
    step = window_seconds * (1.0 - overlap)
    return {
        'n_windows': best_len,
        'start_s': best_start * step,
        'duration_s': (best_len - 1) * step + window_seconds if best_len else 0.0,
    }


def format_dispatcher_line(trip_name: str, summary: Dict, run: Dict) -> str:
    """The one line that would reach the dispatcher's screen."""
    mins = summary['duration_s'] / 60.0
    head = (f"{trip_name}: {mins:.1f} min, "
            f"{100 * summary['rash_fraction']:.0f}% rash windows "
            f"({summary['n_rash_windows']}/{summary['n_windows']}) -> {summary['decision']}")
    if run['n_windows']:
        head += (f"\n    longest sustained episode: {run['duration_s']:.0f} s "
                 f"starting at {run['start_s'] / 60.0:.1f} min")
    return head
