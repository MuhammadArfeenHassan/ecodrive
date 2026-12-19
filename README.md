# ecodrive — on-device classification of rash vs. safe driving

Course project, CSCI 49000-AIT (AI for the Internet of Things), Purdue University Indianapolis, Fall 2026.
Muhammad Arfeen Hassan — individual project.

A phone in a vehicle reads its own accelerometer, classifies 10-second windows as rash or safe,
and aggregates them into **one decision per trip**. Inference runs entirely on the device; only
the per-trip verdict (~200 bytes) would ever cross the network.

**The honest headline: the final result is largely a measurement artifact, and this README explains
exactly how I established that.** I invalidated my own numbers twice. If you read nothing else,
read [What the result actually is](#what-the-result-actually-is).

---

## The problem

A twenty-van plumbing or HVAC operation wants to know which trips deserve a coaching conversation.
Streaming raw inertial data to a server to decide that moves roughly 18 GB/month for a 30-van
fleet. The incumbent alternative is a dongle with a fixed threshold on deceleration, whose failure
mode is false alarms on potholes — and false alarms are what make drivers stop trusting the system.

Three targets were set at the proposal stage:

| Target | Result |
|---|---|
| Beat a tuned fixed-threshold baseline | Met — 0.574 vs 0.292 macro-F1 |
| Model under 1 MB | Met — ~0.3 MB |
| Inference under 50 ms/window | Met — under 1 ms/window |
| On-phone measurement + TFLite export | **Not met** — never built |

## Data

Public Mendeley smartphone driving dataset. Seven recording days, each with a rash (`Day-nR`) and a
safe (`Day-nS`) session. Twelve sessions, **eleven usable** — `Day-3R` contains only 5 seconds and
is dropped.

Establishing what is actually in these files took three attempts:

| | |
|---|---|
| Rows per session | 24,000 – 111,000 |
| **Distinct** readings per session | **~6,300, nearly independent of row count** |
| Consecutive rows that are byte-identical | **91–94%** |
| True sampling rate, 9 of 11 sessions | **5.7 – 8.5 Hz** |
| True rate, `Day-2R` and `Day-6R` | **~99.5 Hz for 61 s, then the sensor freezes** |

The data is **not** in this repo. Download it from Mendeley and unzip the `Day-*` folders into
`data/`. See [DEMO.md](DEMO.md).

## Pipeline

```
load_corrected.py  →  windowing.py  →  features.py  →  evaluate.py  →  aggregate.py
 dedupe, rebuild      10 s windows     50 features     gradient-        ≥10% rash
 clock, 6 Hz grid     50% overlap      per window       boosted trees    → flag trip
```

- **`src/load_corrected.py`** — drops consecutive duplicate readings, rebuilds the clock, resamples
  every session to one 6 Hz grid so a window means the same amount of driving everywhere.
- **`src/windowing.py`** — 10 s windows at 50% overlap, with `min_fill=0.8` and `label_purity=0.9`
  guards. Yields **1,809 windows**: 362 rash, 1,447 safe (20% / 80%).
- **`src/features.py`** — 50 features. Per axis (15 × 3): mean, std, min, max, range, RMS, p10, p90,
  IQR, jerk RMS, jerk max, and four band energies. Plus five orientation-free magnitude channels.
- **`src/evaluate.py`** — `HistGradientBoostingClassifier`, a tuned fixed-threshold baseline, and a
  majority-class floor, all under leave-one-day-out.
- **`src/aggregate.py`** — the decision layer: flag a trip when ≥10% of windows are rash; return
  *inconclusive* rather than guessing when a trip has fewer than 30 windows.

### Why leave-one-day-out

Both sessions of a day are held out **together** — they share a driver, a vehicle and a phone
placement. A random window split would put overlapping windows from the same trip on both sides
(a 50%-overlap window shares half its samples with its neighbour) and would measure memorisation.
This is the Saeb et al. (2017) record-wise vs. subject-wise result.

The dataset has **no driver IDs**, so the proposal's "leave-one-driver-out" is really
leave-one-*day*-out — a weaker control.

## What the result actually is

### Window level

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Gradient-boosted trees | **0.574** | 0.794 |
| Tuned fixed-threshold baseline | 0.292 | 0.780 |
| *Majority class ("always safe")* | *0.444* | *0.800* |

Read both columns together. The model beats the floor on macro-F1 because it finds *some* rash, and
**loses on accuracy** (0.794 vs 0.800) because it pays for that in false positives. Mean fold
macro-F1 is 0.548 ± 0.171, below the majority class's, because **three of seven folds contain no
rash windows at all**. Pooled is the meaningful figure.

### Per class, with support

| Class | Precision | Recall | F1 | Support (test windows) |
|---|---|---|---|---|
| rash | 0.463 | **0.188** | 0.267 | 362 |
| safe | 0.823 | 0.945 | 0.880 | 1,447 |

**Rash recall is 0.188** — the model finds fewer than one rash window in five, missing 294 of 362.
Precision on rash is 0.463, so when it does fire it is wrong more often than not. Whatever
usefulness the system has comes from aggregating these poor window decisions over a whole trip.

### Trip level

| Flag threshold | Trips correct | Rash caught | Safe wrongly flagged |
|---|---|---|---|
| 5% | 7/11 | 3/4 | 3/7 |
| **10%** | **8/11** | **3/4** | **2/7** |
| 20% – 50% | 8/11 | 1/4 | 0/7 |

Two thresholds reach the same 8/11 by opposite routes. The shipped value is 10%, because the only
action is queueing a trip for human review — missing rash costs more than a false alarm.

### The ablation that undermines it

| Features given to the model | Macro-F1 |
|---|---|
| All 50 | **0.574** |
| **Mean \|a\| alone** — one feature | **0.537** |
| Dynamics only — 29 features, no absolute levels | 0.454 |
| Peak jerk alone | 0.430 |
| *Majority floor* | *0.444* |

**A single feature delivers 0.537 of the 0.574.** Strip every absolute-level feature and the model
sits at the floor. The per-session medians say why:

| | Median jerk | Median \|a\| |
|---|---|---|
| `Day-1R` *rash* | 0.63 | 9.82 |
| `Day-2R` *rash* | 1.41 | 9.84 |
| `Day-4R` *rash* | 2.46 | 9.83 |
| `Day-6R` *rash* | 1.13 | 9.91 |
| 7 safe sessions | 0.83 – 2.86 | 9.95 – 10.07 |

**The rash sessions do not have more violent motion** — the safe sessions' median jerk is *higher*
on average. The only clean separation in the dataset is ~0.15 m/s² of mean acceleration magnitude,
which is a phone mounting angle, not a driving style.

So the conclusion I have to accept: **this model separates sessions by which phone recorded them,
not by how the car was driven.**

### The confound

`Day-2R` and `Day-6R` stream at ~99.5 Hz for exactly 61 seconds, then the logger writes the
identical value for the remaining 424 s and 183 s. Every other session samples steadily for its full
length. **Both frozen sessions are labelled rash.** Two of four rash sessions therefore differ from
every safe session in *recording conditions* rather than driving, and any model keying on
high-frequency content separates them for free. Resampling everything to one 6 Hz grid removes that
shortcut — and costs those two sessions all but 11 windows each.

## Two defects I found in my own pipeline

| | Found by | Effect |
|---|---|---|
| **1. Duplicate rows** — assumed 100 Hz from rows ÷ seconds; the true rate is under 7 Hz | Plotting per-session feature medians and seeing jerk and std at exactly `0.000` in 11 of 12 sessions | Only 3 of 50 features were non-degenerate. Midterm result (0.787) void |
| **2. The rebuilt clock** — my own fix spread each timestamp group across exactly one second, but the `Timestamp` format differs by session (`Day-1R` is minute-resolution, 11 distinct values across 16 minutes) | Re-deriving two figures on my own results slide and finding they disagreed with the data | Multi-second gaps filled with interpolated filler. Headline fell **0.784 → 0.574** |

Both were caught by sanity checks, not by the model failing. That is the argument for running them.

**The remaining assumption, stated plainly:** readings are laid out uniformly across each session's
measured span. That is what a fixed-rate sensor poll does, and the near-constant distinct-reading
count per session supports it — but it is an assumption, not a measurement. The alternative, trusting
11 minute-resolution stamps to time 6,295 readings, leaves gaps that resampling can only fill with
invented values.

## Resource cost

~0.3 MB model, under 1 ms per window (≈0.73 ms feature extraction + ≈0.02 ms prediction) against a
5,000 ms budget — a 10 s window arrives every 5 s. **Feature extraction is ~97% of the cost**, so
optimising the classifier would be the wrong move.

Model size and latency vary between runs (0.17 – 0.30 MB observed) because tree structure depends on
the training fold and timing depends on machine load. Both clear the targets by orders of magnitude
either way. Measured on a laptop, **not on a phone**.

## Limitations

- **7 days, 4 rash sessions**, two of which hold 61 s of usable signal. Far too few for any claim
  about a fleet.
- **The rash label is confounded with recording conditions**, as above.
- **No driver IDs**, so the control is weaker than the proposal promised.
- **Instructed driving**, not naturalistic — drivers were told to drive rashly.
- **Single seed**; 3 of 7 folds contain only one class.
- **Laptop, not phone.** No TensorFlow Lite export, no on-device measurement.

What would fix this is data, not a different classifier: rash sessions from more drivers where the
label is not confounded with the recording setup, and a sensor that does not freeze.

## Running it

```bash
pip install -r requirements.txt
# unzip the Mendeley Day-* folders into data/ first — see DEMO.md

python experiments/corrected_eval.py           # window-level and trip-level tables
python experiments/per_class_eval.py           # per-class metrics and confusion matrix
python experiments/ablation.py                 # the check that undermines the result
python experiments/deploy_demo_corrected.py --holdout 4   # end-to-end demo, 2/2 correct
```

`--holdout 2` shows the frozen-sensor case: `Day-2R` returns *inconclusive — trip too short*,
the aggregator declining to decide on 11 windows rather than guessing.

## Repository layout

```
src/          pipeline: loader, windowing, features, evaluation, trip aggregation
experiments/  evaluation, ablation, end-to-end demo
results/      committed outputs — every table in this README is reproducible from these
presentation.pdf   final presentation
progress_report.pdf  midterm report (reports 0.787, superseded by defect 1 above)
```

Superseded code — the original `load_mendeley.py` and the midterm experiment scripts — remains in
the git history rather than at `HEAD`, so nobody runs the broken loader by accident.

## Note on AI assistance

Parts of this codebase and its documentation were written with help from an AI assistant (Claude),
used for implementation, debugging and drafting. The project design, the dataset choice, the
experimental decisions and the verification of every result reported here are my own. Both defects
documented above were found by running sanity checks against the data rather than by trusting any
generated output — which is the point.

## References

- Saeb et al. (2017), *The need to approximate the use-case in clinical machine learning* — on
  record-wise vs. subject-wise cross-validation.
- Banos et al. (2014), *Window size impact in human activity recognition*.
