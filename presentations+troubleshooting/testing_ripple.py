import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import sosfiltfilt, butter
from scipy.stats import zscore

# ========================================================================
# Params
# ========================================================================
filepath      = '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'
n_total       = 384     # 1536 real channels + 4 sync, per your probe_configs
n_channels    = 383
fs            = 30000  # raw AP band sampling rate
rip_std       = 5
center_time   = 773
window        = 1.0
channels_to_check = range(150,180)

# ========================================================================
# Load raw int16 data directly, correct stride this time
# ========================================================================
file_size = os.path.getsize(filepath)
rows = (file_size // 2) // n_total
data = np.memmap(filepath, dtype='int16', mode='r', shape=(rows, n_total))
data = data[:, 0:n_channels]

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
# Buffer to avoid filter edge effects (bigger buffer needed at 30kHz)
# ========================================================================
buffer_samp = 5 * fs
buf_start = max(0, start_samp - buffer_samp)
buf_end   = min(rows, end_samp + buffer_samp)

raw_chunk = np.asarray(data[buf_start:buf_end, list(channels_to_check)], dtype='int16')
filt_raw = bandpass(raw_chunk, 0.5, 500, 4)

rip_band_chunk = bandpass(raw_chunk, 100, 250, 4)
rip_env_chunk  = envelope_amplitude(rip_band_chunk, 0.025)

rel_start = start_samp - buf_start
rel_end   = end_samp - buf_start
raw_win = filt_raw[rel_start:rel_end, :]
band_win = rip_band_chunk[rel_start:rel_end, :]
env_win = rip_env_chunk[rel_start:rel_end, :]

# ========================================================================
# Plot
# ========================================================================
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
titles = ['Raw LFP filt (int16, raw units)', 'Ripple-band filtered (100-250 Hz)', 'Envelope (z-scored)']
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
plt.savefig('/tmp/ripple_diagnostic_raw.png', dpi=150)
plt.show()

print(f"\nPeak envelope z-score per channel near t={center_time}s:")
for i, ch in enumerate(channels_to_check):
    peak_z = np.max(env_win[:, i])
    print(f"  Channel {ch}: peak z = {peak_z:.2f}  {'<-- ABOVE threshold' if peak_z > rip_std else ''}")