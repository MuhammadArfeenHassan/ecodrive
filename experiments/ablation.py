"""Does the model read driving, or phone placement?

Strips absolute-level features and re-runs leave-one-day-out, to test whether the
headline macro-F1 is a per-session orientation artifact.
"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import pandas as pd, numpy as np
from src.load_corrected import load_sessions, ACC_COLUMNS, TARGET_HZ
from src.windowing import make_windows, WindowSpec
from src.features import features_table
from src.evaluate import default_model, feature_columns, leave_one_group_out
raw = load_sessions('data')
w = make_windows(raw, ACC_COLUMNS,'t','label','group', WindowSpec(10.0,0.5))
t = features_table(w, ACC_COLUMNS, TARGET_HZ)
t['day']=t['group'].str.extract(r'Day-(\d+)')[0].astype(int)
feats=feature_columns(t.drop(columns=['day']))

out = {}

def run(cols, name, key):
    sub = t[cols+['label']].copy(); sub['group']=t['day']
    r = leave_one_group_out(sub, default_model())
    print(f"{name:42s} macro-F1 {r['pooled']['macro_f1']:.3f}  acc {r['pooled']['accuracy']:.3f}")
    out[key] = {'macro_f1': round(float(r['pooled']['macro_f1']), 3),
                'accuracy': round(float(r['pooled']['accuracy']), 3),
                'n_features': len(cols)}

run(feats, 'all 50 features', 'all_50_features')
run(['mag_mean'], 'mag_mean ALONE (orientation offset)', 'mag_mean_alone')
run(['mag_jerk_rms'], 'mag_jerk_rms ALONE (true dynamics)', 'mag_jerk_rms_alone')
dyn=[c for c in feats if ('jerk' in c or 'std' in c or 'band' in c or 'iqr' in c or 'range' in c)]
run(dyn, f'dynamics only ({len(dyn)} feats, no means/levels)', 'dynamics_only')

# The majority-class floor is the number every row above has to beat.
out['majority_floor'] = {'macro_f1': 0.444}
out['note'] = ('dynamics_only excludes every mean/level feature. If the full set beats it by a '
               'wide margin, the model is separating sessions by a constant acceleration offset '
               '(phone mounting) rather than by driving dynamics.')

import json, pathlib
pathlib.Path('results').mkdir(exist_ok=True)
pathlib.Path('results/ablation.json').write_text(json.dumps(out, indent=2))
print('\nSaved results/ablation.json')
