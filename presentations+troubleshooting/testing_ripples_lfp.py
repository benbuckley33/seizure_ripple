import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import sosfiltfilt, butter
from scipy.stats import zscore

# ========================================================================
# Params
# ========================================================================
filepath      = '/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'  # <-- update
n_channels    = 1536          # real channels only (already stripped of sync)
fs            = 1000          # downsampled rate from convert_to_lfp
rip_std       = 5
center_time   = 773            # seconds
window        = 1.0            # seconds, +/- around center_time
channels_to_check = range(188,189)   # as many channels as you want

# If you saved downsampled_rows at conversion time, hardcode it here for speed.
# Otherwise this infers it from file size (safe as long as dtype/n_channels match).
downsampled_rows = None

# ========================================================================
# Load
# ========================================================================
# --- If this is a raw memmap .dat file (float32, no header) ---
if downsampled_rows is None:
    file_size = os.path.getsize(filepath)
    downsampled_rows = file_size // (4 * n_channels)   # 4 bytes per float32
data = np.memmap(filepath, dtype='float32', mode='r', shape=(downsampled_rows, n_channels))

# --- If instead this is an actual .npy file, swap the two lines above for: ---
# data = np.load(filepath, mmap_mode='r')

print(f"Loaded shape: {data.shape}, fs={fs}")

start_samp = int((center_time - window) * fs)
end_samp   = int((center_time + window) * fs)
t = np.arange(start_samp, end_samp) / fs

# ========================================================================
# Filtering functions
# ========================================================================
def bandpass(lfp_chunk, lfreq, hfreq, filt_order):
    sos = butter(filt_order, [lfreq, hfreq], btype='bandpass', output='sos', fs=fs)
    return sosfiltfilt(sos, lfp_chunk, axis=0)

def envelope_amplitude(filt_lfp, bin_time):
    abs_trace = np.abs(filt_lfp)
    win_samples = int(round(fs * bin_time))
    kernel = np.ones(win_samples) / win_samples
    smoothed = np.array([
        np.convolve(abs_trace[:, ch], kernel, mode='same')
        for ch in range(filt_lfp.shape[1])
    ]).T
    return zscore(smoothed)

# ========================================================================
# Buffer to avoid filter edge effects (small now, since fs=1000 not 30000)
# ========================================================================
buffer_samp = int(2 * fs)   # 2 s padding at 1 kHz is plenty for a 100 Hz highpass
buf_start = max(0, start_samp - buffer_samp)
buf_end   = min(data.shape[0], end_samp + buffer_samp)

raw_chunk = np.asarray(data[buf_start:buf_end, list(channels_to_check)], dtype='float32')
rip_band_chunk = bandpass(raw_chunk, 100, 250, 4)
rip_env_chunk  = envelope_amplitude(rip_band_chunk, 0.025)

rel_start = start_samp - buf_start
rel_end   = end_samp - buf_start
raw_win  = raw_chunk[rel_start:rel_end, :]
band_win = rip_band_chunk[rel_start:rel_end, :]
env_win  = rip_env_chunk[rel_start:rel_end, :]

# ========================================================================
# Plot
# ========================================================================
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
titles = ['LFP (converted, float32)', 'Ripple-band filtered (100-250 Hz)', 'Envelope (z-scored)']
data_arrs = [raw_win, band_win, env_win]

for ax, arr, title in zip(axes, data_arrs, titles):
    spacing = np.nanstd(arr) * 6 if title != 'Envelope (z-scored)' else 8
    for i, ch in enumerate(channels_to_check):
        ax.plot(t, arr[:, i] + i * spacing, linewidth=0.7)
        ax.text(t[0], i * spacing, str(ch), fontsize=6, va='center')
    ax.set_title(title)
    ax.axvline(center_time, color='r', linestyle='--', alpha=0.5)

for i, ch in enumerate(channels_to_check):
    axes[2].axhline(rip_std + i * 8, color='k', linestyle=':', linewidth=0.5, alpha=0.4)

axes[-1].set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig('/tmp/ripple_diagnostic_clean.png', dpi=150)
plt.show()

print(f"\nPeak envelope z-score per channel near t={center_time}s:")
for i, ch in enumerate(channels_to_check):
    peak_z = np.max(env_win[:, i])
    print(f"  Channel {ch}: peak z = {peak_z:.2f}  {'<-- ABOVE threshold' if peak_z > rip_std else ''}")