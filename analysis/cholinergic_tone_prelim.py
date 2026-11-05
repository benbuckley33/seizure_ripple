import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy.signal import decimate, butter, filtfilt
from spike2loader import as_python_data

file_path = '/media/ben4X/(G)Cholinergic_Tone/Ben_Ach3.0_261029_000.smrx'
metadata, data = as_python_data(file_path)

# Pull out raw arrays (works whether the loader gives Series, DataFrames or arrays)
def get(name):
    return np.asarray(data[name]).squeeze().astype(float)

sig_raw, iso_raw = get('465'), get('405')
fs = 1000.0

# 1. Downsample to 50 Hz (anti-aliased) and gently low-pass
q = 20
sig = decimate(sig_raw, q, zero_phase=True)
iso = decimate(iso_raw, q, zero_phase=True)
fs_ds = fs / q
b, a = butter(2, 2.0 / (fs_ds / 2), btype="low")   # 2 Hz cutoff; raise if you need faster transients
sig, iso = filtfilt(b, a, sig), filtfilt(b, a, iso)
t = np.arange(len(sig)) / fs_ds                      # seconds

# 2. Fit 405 to 465, then dF/F (%)
slope, intercept = np.polyfit(iso, sig, 1)
fitted_iso = slope * iso + intercept
dff = 100 * (sig - fitted_iso) / fitted_iso
mark_times = [998.026, 1173.492]           
from scipy.signal import butter, sosfiltfilt

# --- Band-pass the ΔF/F (full trace) ---
low_hz, high_hz = 0.0001, .5    # adjust to taste
sos = butter(2, [low_hz, high_hz], btype="band", fs=fs_ds, output="sos")
dff_bp = sosfiltfilt(sos, dff)

# --- Crop to minute 16-30 ---
t_min = t / 60
win = (t_min >= 6) & (t_min <= 30)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(t_min[win], dff_bp[win], color='k', lw=0.8)
ax.axhline(0, color='gray', lw=0.5)
ax.set_ylim(-25,25)

# TextMark times that fall inside the window
for m in mark_times:
    if 16 <= m/60 <= 30:
        ax.axvline(m/60, color='r', ls='--', lw=0.8)

ax.set_xlim(15, 30)
ax.set_xlabel('Time (min)')
ax.set_ylabel('ΔF/F (%)')
plt.savefig('/media/ben4X/(G)Cholinergic_Tone/iso_chol.svg', format='svg')
plt.tight_layout(); plt.show()
