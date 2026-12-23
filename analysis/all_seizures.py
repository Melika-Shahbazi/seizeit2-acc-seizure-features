"""
Compare every annotated seizure of SeizeIT2 sub-001 (ses-01) with the patient's
normal background movement, for both ACC sensors (upper back and chest).

For each seizure, 30 background segments of the same length are drawn at random
from the same recording, at least 30 min away from any annotated event
(seizures and 'impd' = impaired signal quality). The seizure's segment-level
feature value is ranked against these 30 values (percentile).
Run from the repo root:  python analysis/all_seizures.py <path_to_bids_root>
"""
import os, sys
import numpy as np, pandas as pd, mne
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from acc_features import *

mne.set_log_level("ERROR")
BIDS = sys.argv[1]
RUNS = ["01", "02", "03", "04", "05", "06", "07", "08", "09"]
SENSORS = {"upper back": ["EEG SD ACC X", "EEG SD ACC Y", "EEG SD ACC Z"],
           "chest": ["ECGEMG SD ACC X", "ECGEMG SD ACC Y", "ECGEMG SD ACC Z"]}
N_BG, BUFFER = 30, 1800.0
rng = np.random.default_rng(42)

def segment_summary(mag, sf):
    """Segment-level features: mean of the per-window features, plus RMS."""
    f = window_features(mag, sf)
    out = {k: float(np.mean(v)) for k, v in f.items()}
    out["rms"] = float(np.sqrt(np.mean((mag - mag.mean()) ** 2)))
    return out

# list of annotated events per run
events = {r: pd.read_csv(f"{BIDS}/sub-001/ses-01/eeg/sub-001_ses-01_task-szMonitoring_run-{r}_events.tsv", sep="\t") for r in RUNS}
summary = pd.concat([e.assign(run=r) for r, e in events.items()])[["run", "onset", "duration", "eventType"]]
summary.to_csv("results/annotations_sub-001_ses-01.csv", index=False)

rows = []
for run, ev in events.items():
    seizures = ev[ev.eventType.str.startswith("sz")]
    if seizures.empty:
        continue
    for sensor, chans in SENSORS.items():
        raw = mne.io.read_raw_edf(f"{BIDS}/sub-001/ses-01/mov/sub-001_ses-01_task-szMonitoring_run-{run}_mov.edf", preload=True).pick(chans)
        sf = raw.info["sfreq"]; mag = magnitude(raw.get_data()); T = mag.size / sf
        busy = [(r.onset - BUFFER, r.onset + r.duration + BUFFER) for r in ev.itertuples() if r.eventType != "bckg"]
        for sz in seizures.itertuples():
            cut = lambda t0: mag[int(t0 * sf):int((t0 + sz.duration) * sf)]
            s_feat = segment_summary(cut(sz.onset), sf)
            starts = []
            while len(starts) < N_BG:
                t0 = rng.uniform(0, T - sz.duration)
                if all(not (t0 < b and t0 + sz.duration > a) for a, b in busy):
                    starts.append(t0)
            bg = pd.DataFrame([segment_summary(cut(t0), sf) for t0 in starts])
            for k, v in s_feat.items():
                rows.append({"run": run, "seizure_type": sz.eventType, "onset_s": sz.onset, "duration_s": sz.duration,
                             "sensor": sensor, "feature": k, "seizure_value": v, "background_median": bg[k].median(),
                             "background_p05": bg[k].quantile(.05), "background_p95": bg[k].quantile(.95),
                             "percentile": 100 * float((bg[k] < v).mean())})
res = pd.DataFrame(rows); res.to_csv("results/all_seizures_vs_background.csv", index=False)

# ---------- Figure 11: percentile heat map ----------
feats = ["rms", "low", "mid", "seizure", "entropy"]
labels = {"rms": "RMS", "low": "0.5-2 Hz", "mid": "2-5 Hz", "seizure": "5-10 Hz", "entropy": "Entropy"}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for a, sensor in zip(ax, SENSORS):
    sub = res[res.sensor == sensor].pivot_table(index=["run", "seizure_type"], columns="feature", values="percentile")[feats]
    im = a.imshow(sub.values, cmap="RdBu_r", vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(sub.values): a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9)
    a.set_xticks(range(len(feats)), [labels[f] for f in feats]); a.set_title(f"{sensor} sensor")
    a.set_yticks(range(len(sub)), [f"run-{r}\n{t}" for r, t in sub.index], fontsize=8)
fig.colorbar(im, ax=ax, label="Percentile vs 30 background segments")
os.makedirs("report_figures", exist_ok=True)
fig.savefig("report_figures/figure11.png", dpi=130, bbox_inches="tight"); plt.close(fig)

pd.set_option("display.width", 220)
print(res.pivot_table(index=["sensor", "run", "seizure_type"], columns="feature", values="percentile")[feats].round(0))
