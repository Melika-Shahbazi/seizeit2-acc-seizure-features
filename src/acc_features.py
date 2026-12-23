"""
acc_features.py
Frequency-domain features for wearable accelerometry (ACC) seizure analysis.

All functions work on 1D numpy arrays sampled at `sfreq` Hz (25 Hz in SeizeIT2).
"""
import numpy as np
from scipy.signal import welch
from scipy.signal.windows import hann
from scipy.fft import rfft, rfftfreq

# Frequency bands used in the report (Hz)
BANDS = {
    "low": (0.5, 2.0),       # slow large-body movement
    "mid": (2.0, 5.0),       # tremor-like activity
    "seizure": (5.0, 10.0),  # clonic shaking range
    "high": (10.0, 12.5),    # near the Nyquist limit
}


def magnitude(acc_xyz):
    """Euclidean norm of a (3, n_samples) ACC array."""
    return np.sqrt(np.sum(acc_xyz ** 2, axis=0))


def make_windows(signal, sfreq, window_sec=4.0, overlap=0.5):
    """Split a signal into overlapping windows -> (n_windows, window_size)."""
    window_size = int(window_sec * sfreq)           # 4 s -> 100 samples
    step = int(window_size * (1 - overlap))         # 50 % -> 50 samples
    starts = range(0, len(signal) - window_size + 1, step)
    return np.array([signal[s:s + window_size] for s in starts])


def fft_power(windows):
    """Hann-windowed FFT power per window, after removing each window's mean."""
    taper = hann(windows.shape[1])
    centered = windows - windows.mean(axis=1, keepdims=True)   # remove gravity / DC
    return np.abs(rfft(centered * taper, axis=1)) ** 2


def welch_psd(windows, sfreq):
    """Welch PSD per window. Returns (freqs, psd) with psd (n_windows, n_freqs)."""
    freqs, psd = welch(windows, fs=sfreq, nperseg=windows.shape[1], axis=1)
    return freqs, psd


def band_power(psd, freqs, low, high):
    """Sum of PSD values inside [low, high] Hz, one value per window."""
    mask = (freqs >= low) & (freqs <= high)
    return psd[:, mask].sum(axis=1)


def spectral_entropy(psd, freqs, low=0.5, high=10.0):
    """Shannon entropy (natural log) of the normalized PSD in [low, high] Hz."""
    mask = (freqs >= low) & (freqs <= high)
    p = psd[:, mask] / psd[:, mask].sum(axis=1, keepdims=True)
    return -np.sum(p * np.log(p + 1e-12), axis=1)


def window_features(signal, sfreq):
    """All per-window features of one segment, as a dict of arrays."""
    windows = make_windows(signal, sfreq)
    freqs, psd = welch_psd(windows, sfreq)
    feats = {name: band_power(psd, freqs, lo, hi) for name, (lo, hi) in BANDS.items()}
    feats["total"] = band_power(psd, freqs, 0.5, 12.5)
    feats["entropy"] = spectral_entropy(psd, freqs)
    return feats


def axis_features(signal, sfreq, nperseg=256):
    """Whole-segment features of one axis (dominant freq, centroid, band powers)."""
    f, p = welch(signal, fs=sfreq, nperseg=min(nperseg, len(signal)))
    keep = f >= 0.5                      # ignore DC and slow drift
    low = p[(f >= 0.5) & (f <= 2)].sum()
    mid = p[(f > 2) & (f <= 5)].sum()
    return {
        "dominant_freq": f[keep][np.argmax(p[keep])],
        "low_freq_power": low,
        "mid_freq_power": mid,
        "total_power": p[keep].sum(),
        "spectral_centroid": np.sum(f[keep] * p[keep]) / np.sum(p[keep]),
        "low_mid_ratio": low / mid,
    }


def cohens_d(a, b):
    """Cohen's d with pooled standard deviation (a minus b)."""
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / pooled
