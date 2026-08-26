import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import sosfiltfilt, butter
from scipy.stats import zscore

# ========================================================================
# Params
# ========================================================================
data          = '/media/ben2X/E057real_catgt_lfp.npy'  # or raw .bin path
n_channels    = 1536
fs            = 1000       # 1000 if using the converted .npy, 30000 if raw .bin
rip_std       = 5
center_time   = 470.9
window        = 1.0
channels_to_check = range(165, 196)

is_npy = data.endswith('.npy')

# ========================================================================
# Load data
# ========================================================================
if is_npy:
    lfp = np.load(data, mmap_mode='r', allow_pickle = True)
    n_samples = lfp.shape[0]
else:
    file_size = os.path.getsize(data)
    n_samples = file_size // (n_channels * 4)
    lfp = np.memmap(data, dtype='float32', mode='r', shape=(n_samples, n_channels))

print(f"Loaded array shape: {lfp.shape}")

start_samp = int((center_time - window) * fs)
end_samp   = int((center_time + window) * fs)
t = np.arange(start_samp, end_samp) / fs

# ========================================================================
# Filtering functions (identical to get_ripples)
# ========================================================================
def bandpass(lfp_chunk, lfreq, hfreq, filt_order):
    sos = butter(filt_order, [lfreq, hfreq], btype='bandpass', output='sos', fs=fs)
    return sosfiltfilt(sos, lfp_chunk, axis=0)

def envelope_amplitude(filt_lfp, bin_time):
    abs_trace = np.abs(filt_lfp)
    win_samples = int(round(fs * bin_time))
    kernel = np.ones(win_samples) / win_samples
    if filt_lfp.ndim == 1:
        smoothed = np.convolve(abs_trace, kernel, mode='same')
    else:
        smoothed = np.array([
            np.convolve(abs_trace[:, ch], kernel, mode='same')
            for ch in range(filt_lfp.shape[1])
        ]).T
    return zscore(smoothed)

# ========================================================================
# Buffer padding to avoid filter edge effects at the window boundaries
# ========================================================================
buffer_samp = 5 * fs
buf_start = max(0, start_samp - buffer_samp)
buf_end   = min(n_samples, end_samp + buffer_samp)

raw_chunk = np.asarray(lfp[buf_start:buf_end, list(channels_to_check)])
rip_band_chunk = bandpass(raw_chunk, 100, 250, 4)
rip_env_chunk  = envelope_amplitude(rip_band_chunk, 0.025)

rel_start = start_samp - buf_start
rel_end   = end_samp - buf_start
raw_win = raw_chunk[rel_start:rel_end, :]
band_win = rip_band_chunk[rel_start:rel_end, :]
env_win = rip_env_chunk[rel_start:rel_end, :]

# ========================================================================
# Plot
# ========================================================================
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
titles = ['Raw LFP', 'Ripple-band filtered (100-250 Hz)', 'Envelope (z-scored)']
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
plt.savefig('/tmp/ripple_diagnostic.png', dpi=150)
plt.show()

# ========================================================================
# Peak z-scores per channel
# ========================================================================
print(f"\nPeak envelope z-score per channel near t={center_time}s:")
for i, ch in enumerate(channels_to_check):
    peak_z = np.max(env_win[:, i])
    print(f"  Channel {ch}: peak z = {peak_z:.2f}  {'<-- ABOVE threshold' if peak_z > rip_std else ''}")