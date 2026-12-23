"""
Detailed analysis of one annotated seizure of SeizeIT2 sub-001 (run-03).
Seizure: focal impaired awareness, non-motor, onset 57975 s, 72 s.
Baseline: same length, ending 30 min before onset.
Run from the repo root:  python analysis/primary_seizure.py <path_to_bids_root>
"""
import os, sys, json
import numpy as np, pandas as pd, mne
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ranksums
from scipy.signal import spectrogram
sys.path.insert(0, "src")
from acc_features import *

mne.set_log_level("ERROR")
BIDS = sys.argv[1]
RUN, ONSET, DUR = "03", 57975.0, 72.0
BUFFER = 1800.0                                  # 30 min gap before onset
BASE_START = ONSET - BUFFER - DUR
ACC = ["EEG SD ACC X", "EEG SD ACC Y", "EEG SD ACC Z"]
FIG = "report_figures"
os.makedirs(FIG, exist_ok=True)                  # created on the first run

raw = mne.io.read_raw_edf(f"{BIDS}/sub-001/ses-01/mov/sub-001_ses-01_task-szMonitoring_run-{RUN}_mov.edf", preload=True)
sf = raw.info["sfreq"]
info = {"sfreq": sf, "n_samples": raw.n_times, "duration_s": raw.n_times / sf, "n_channels": len(raw.ch_names)}

def segment(t0):
    return raw.copy().crop(tmin=t0, tmax=t0 + DUR, include_tmax=False).pick(ACC).get_data()

sz_xyz, bg_xyz = segment(ONSET), segment(BASE_START)
sz_mag, bg_mag = magnitude(sz_xyz), magnitude(bg_xyz)
t = np.arange(sz_mag.size) / sf

# ---------- Figure 3: raw axes ----------
fig, ax = plt.subplots(3, 2, figsize=(12, 7), sharex=True)
for i, name in enumerate("XYZ"):
    ax[i, 0].plot(t, bg_xyz[i], lw=0.7, color="tab:gray"); ax[i, 0].set_ylabel(f"ACC {name} (g)")
    ax[i, 1].plot(t, sz_xyz[i], lw=0.7, color="tab:red")
ax[0, 0].set_title(f"Non-seizure ({BASE_START:.0f}-{BASE_START+DUR:.0f} s)")
ax[0, 1].set_title(f"Seizure ({ONSET:.0f}-{ONSET+DUR:.0f} s)")
for a in ax[-1]: a.set_xlabel("Time in segment (s)")
fig.tight_layout(); fig.savefig(f"{FIG}/figure3.jpg", dpi=130); plt.close(fig)

# ---------- Figure 4: magnitude ----------
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
ax[0].plot(t, sz_mag, color="tab:red", lw=0.8); ax[0].set_title("Seizure: movement magnitude")
ax[1].plot(t, bg_mag, color="tab:gray", lw=0.8); ax[1].set_title("Non-seizure: movement magnitude")
for a in ax: a.set_ylabel("Magnitude (g)"); a.grid(alpha=.3)
ax[1].set_xlabel("Time in segment (s)")
fig.tight_layout(); fig.savefig(f"{FIG}/figure4.jpg", dpi=130); plt.close(fig)

# ---------- windows, FFT, Welch ----------
W_sz, W_bg = make_windows(sz_mag, sf), make_windows(bg_mag, sf)
f_fft = rfftfreq(W_sz.shape[1], 1 / sf)
P_fft_sz, P_fft_bg = fft_power(W_sz), fft_power(W_bg)
f_w, P_sz = welch_psd(W_sz, sf); _, P_bg = welch_psd(W_bg, sf)

res = {"info": info, "n_windows": int(W_sz.shape[0]), "fft_shape": list(P_fft_sz.shape), "welch_shape": list(P_sz.shape),
       "baseline": [BASE_START, BASE_START + DUR], "seizure": [ONSET, ONSET + DUR]}
res["fft_bp"] = {b: [float(band_power(P_fft_sz, f_fft, lo, hi).mean()), float(band_power(P_fft_bg, f_fft, lo, hi).mean())] for b, (lo, hi) in BANDS.items()}
res["welch_bp"] = {b: [float(band_power(P_sz, f_w, lo, hi).mean()), float(band_power(P_bg, f_w, lo, hi).mean())] for b, (lo, hi) in BANDS.items()}

F_sz, F_bg = window_features(sz_mag, sf), window_features(bg_mag, sf)
res["ratio_sz_band"] = [float((F_sz["seizure"] / F_sz["total"]).mean()), float((F_bg["seizure"] / F_bg["total"]).mean())]
res["power_increase_factor"] = float(F_sz["seizure"].mean() / F_bg["seizure"].mean())
res["entropy"] = [float(F_sz["entropy"].mean()), float(F_bg["entropy"].mean())]

# ---------- statistics (window level) ----------
stats = []
for key, label in [("low", "Low-freq power (0.5-2 Hz)"), ("mid", "Mid-freq power (2-5 Hz)"),
                   ("seizure", "Seizure band power (5-10 Hz)"), ("entropy", "Spectral entropy")]:
    a, b = F_sz[key], F_bg[key]
    stats.append({"feature": label, "seizure_mean": a.mean(), "baseline_mean": b.mean(),
                  "pct_change": 100 * (a.mean() - b.mean()) / b.mean(),
                  "p": ranksums(a, b).pvalue, "d": cohens_d(a, b),
                  "frac_sz_windows_below_bg_min": float(np.mean(a < b.min())),
                  "frac_sz_windows_above_bg_max": float(np.mean(a > b.max()))})
# check without overlap (independent windows)
Fn_sz = {k: v[::2] for k, v in F_sz.items()}; Fn_bg = {k: v[::2] for k, v in F_bg.items()}
for s, key in zip(stats, ["low", "mid", "seizure", "entropy"]):
    s["p_no_overlap"] = ranksums(Fn_sz[key], Fn_bg[key]).pvalue
    s["d_no_overlap"] = cohens_d(Fn_sz[key], Fn_bg[key]); s["n_no_overlap"] = len(Fn_sz[key])
stats = pd.DataFrame(stats); stats.to_csv("results/primary_stats.csv", index=False)

# ---------- axis-wise ----------
axis_rows = []
for i, name in enumerate("XYZ"):
    a, b = axis_features(sz_xyz[i], sf), axis_features(bg_xyz[i], sf)
    for k in a:
        axis_rows.append({"axis": name, "feature": k, "baseline": b[k], "seizure": a[k], "pct_change": 100 * (a[k] - b[k]) / b[k]})
axis = pd.DataFrame(axis_rows); axis.to_csv("results/primary_axis_features.csv", index=False)

# ---------- Figure 5: spectrograms from window PSDs ----------
vmax = max(P_sz[:, f_w >= 0.5].max(), P_bg[:, f_w >= 0.5].max())
tw = np.arange(W_sz.shape[0]) * 2 + 2
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for a, P, title in [(ax[0], P_sz, "Seizure"), (ax[1], P_bg, "Non-seizure")]:
    m = a.pcolormesh(tw, f_w, P.T, shading="nearest", vmin=0, vmax=vmax, cmap="viridis")
    a.set_ylim(0.5, 12.5); a.set_ylabel("Frequency (Hz)"); a.set_title(f"{title}: Welch PSD per 4 s window")
ax[1].set_xlabel("Window center (s)"); fig.colorbar(m, ax=ax, label="PSD (g$^2$/Hz)")
fig.savefig(f"{FIG}/figure5.jpg", dpi=130); plt.close(fig)

# ---------- Figure 6: raw X, Y vs STFT ----------
fig, ax = plt.subplots(2, 2, figsize=(13, 7))
for i, name in enumerate("XY"):
    ax[i, 0].plot(t, sz_xyz[i], lw=0.7); ax[i, 0].set_title(f"Seizure ACC {name} (raw)"); ax[i, 0].set_xlabel("Time (s)")
    fs_, ts_, S = spectrogram(sz_xyz[i] - sz_xyz[i].mean(), fs=sf, nperseg=64, noverlap=48)
    ax[i, 1].pcolormesh(ts_, fs_, S, shading="gouraud"); ax[i, 1].set_ylim(0, 12.5)
    ax[i, 1].set_title(f"Seizure ACC {name} (STFT)"); ax[i, 1].set_xlabel("Time (s)"); ax[i, 1].set_ylabel("Hz")
fig.tight_layout(); fig.savefig(f"{FIG}/figure6.jpg", dpi=130); plt.close(fig)

# ---------- Figure 7: mean magnitude features ----------
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
for a, (_, r) in zip(ax, stats.iterrows()):
    a.bar(["Non-seizure", "Seizure"], [r.baseline_mean, r.seizure_mean], color=["tab:gray", "tab:red"])
    a.set_title(f"{r['feature']}\n{r['pct_change']:+.1f} %", fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/figure7.png", dpi=130); plt.close(fig)

# ---------- Figure 9: axis bars ----------
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a, feat in zip(ax, ["low_freq_power", "mid_freq_power", "spectral_centroid"]):
    sub = axis[axis.feature == feat]; x = np.arange(3)
    a.bar(x - .2, sub.baseline, .4, label="Non-seizure", color="tab:gray"); a.bar(x + .2, sub.seizure, .4, label="Seizure", color="tab:red")
    a.set_xticks(x, ["X", "Y", "Z"]); a.set_title(feat.replace("_", " "))
ax[0].legend(); fig.tight_layout(); fig.savefig(f"{FIG}/figure9.png", dpi=130); plt.close(fig)

# ---------- Figure 10: entropy and low-band per window ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a, key, lab in [(ax[0], "entropy", "Spectral entropy"), (ax[1], "low", "Low-band power (0.5-2 Hz)")]:
    a.plot(tw, F_bg[key], "o-", color="tab:gray", ms=3, label="Non-seizure"); a.plot(tw, F_sz[key], "o-", color="tab:red", ms=3, label="Seizure")
    a.set_xlabel("Window center (s)"); a.set_title(lab)
ax[1].set_yscale("log"); ax[0].legend(); fig.tight_layout(); fig.savefig(f"{FIG}/figure10.png", dpi=130); plt.close(fig)

json.dump(res, open("results/primary_summary.json", "w"), indent=2, default=float)
pd.set_option("display.width", 220)
print(json.dumps(res, indent=1, default=float)); print(stats.round(6).to_string(index=False)); print(axis.round(5).to_string(index=False))
