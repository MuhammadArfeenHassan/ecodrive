# Running the live demo

One command, about 40 seconds. Raw accelerometer CSVs in, a dispatcher decision out,
on a recording day the model never saw in training.

## One-time setup

```powershell
cd C:\Users\muham\ecodrive
python -m pip install numpy pandas scikit-learn scipy joblib
```

## Point it at the data

The sessions live in your Downloads:

```
C:\Users\muham\Downloads\9vr83n7z5j-2\9vr83n7z5j-2\Day-1R\Day-1R\Accelerometer.csv
```

Copy the twelve `Day-*` folders into `ecodrive\data\` once:

```powershell
Copy-Item "C:\Users\muham\Downloads\9vr83n7z5j-2\9vr83n7z5j-2\Day-*" -Destination .\data\ -Recurse
```

## The demo command

```powershell
python experiments\deploy_demo_corrected.py --holdout 4
```

Expected output, with day 4 held out of training (flag threshold 10%):

```
Day-4R: 12.6 min, 17% rash windows (25/150) -> FLAG for coaching review
    longest sustained episode: 45 s starting at 2.7 min
    ground truth: rash
Day-4S: 16.5 min, 0% rash windows (0/197) -> no action
    ground truth: safe

Trip-level decisions correct: 2/2
```

Both decisions correct, on a day the model never saw.

`--holdout 2` shows the frozen-sensor case instead: Day-2R has only 11 usable windows
after resampling, so the aggregator returns `inconclusive (trip too short)` rather than
calling the trip on too little evidence. Worth running if the room is engaged.

`--holdout 1` is the miss: Day-1R and Day-1S both come back at 17% and neither flags.

## What to say while it runs

Live: windowing, feature extraction, per-window prediction, trip aggregation.
Replayed: the sensor stream, from a recorded public dataset rather than a phone.

## If it fails on the day

The deck's demo slide carries the expected output. Say you are narrating recorded
output rather than running it, and move on. Do not debug in front of the room.

## Reproducing the other numbers in the talk

```powershell
python experiments\corrected_eval.py      # window-level and trip-level tables
python experiments\ablation.py            # the dynamics-only check
```
