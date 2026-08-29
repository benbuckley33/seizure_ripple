import numpy as np
from scipy import signal
import os
import matplotlib.pyplot as plt

raw_path = '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'  # adjust to actual accessible path
n_total = 385
n_channels = 384
fs_raw = 30000
chan_dist = 15

file_size = os.path.getsize(raw_path)
rows = (file_size // 2) // n_total
raw = np.memmap(raw_path, dtype='int16', mode='r', shape=(rows, n_total))

# pull a window with generous padding for filter edge effects
ripple_sample_raw = int(4203.27 * fs_raw)
pad = int(2 * fs_raw)  # 2s padding each side for filtfilt edge effects
s0 = ripple_sample_raw - pad
s1 = ripple_sample_raw + pad

window_raw = raw[s0:s1, 0:n_channels].astype(np.float64)  # int16 -> float64 for filtering

# 0.5-500 Hz bandpass at native 30kHz, no downsampling
sos = signal.butter(4, [0.5, 500], btype='bandpass', fs=fs_raw, output='sos')
filtered = signal.sosfiltfilt(sos, window_raw, axis=0)

# trim off the padding, keep only the central ~1s around the ripple
center = pad
half_keep = int(0.5 * fs_raw)
lfp_native = filtered[center - half_keep: center + half_keep, :]

# combine paired electrodes at same depth (same convention as before)
lfp_native_1d = (lfp_native[:, 0::2] + lfp_native[:, 1::2]) / 2.0

bad_channels_native = [120, 144]  # adjust based on what you confirm visually
for ch in bad_channels_native:
    if 0 < ch < lfp_native_1d.shape[1] - 1:
        lfp_native_1d[:, ch] = (lfp_native_1d[:, ch-1] + lfp_native_1d[:, ch+1]) / 2


time_native = (np.arange(lfp_native_1d.shape[0]) - half_keep) / fs_raw

# CSD at native 30kHz resolution
from scipy.ndimage import gaussian_filter1d
lfp_smooth = gaussian_filter1d(lfp_native_1d, sigma=3, axis=1)  # sigma in channels, try 1-3
csd_native = np.full_like(lfp_smooth, np.nan)
for i in range(1, lfp_smooth.shape[1] - 1):
    csd_native[:, i] = -(lfp_smooth[:, i-1] - 2*lfp_smooth[:, i] + lfp_smooth[:, i+1]) / chan_dist**2

ch_start, ch_end = 95, 175
csd_sub = csd_native[:, ch_start:ch_end]
limit = np.nanpercentile(np.abs(csd_sub), 99)

plt.figure(figsize=(14, 6))
plt.imshow(csd_sub.T, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto',
           extent=[time_native[0], time_native[-1], ch_end, ch_start])
plt.axvline(0, color='k', linestyle='--', alpha=0.6)
plt.colorbar(label='CSD (native 30kHz, raw pipeline bypassed)')
plt.xlabel('Time relative to ripple (s)')
plt.ylabel('Channel')
plt.title('CSD directly from raw .bin, bypassing convert_to_lfp entirely')
plt.tight_layout()
plt.show()




# from scipy import signal as sig

# # --- ripple-band filtered trace (100-250 Hz), for a subset of channels near the CSD action ---
# ripple_sos = sig.butter(4, [100, 250], btype='bandpass', fs=fs_raw, output='sos')
# ripple_band = sig.sosfiltfilt(ripple_sos, lfp_native_1d, axis=0)

# fig, ax = plt.subplots(3, 1, figsize=(14, 12), sharex=True,
#                         gridspec_kw={'height_ratios': [2, 2, 3]})

# # Panel 1: raw LFP stack (offset), channels spanning the CSD action
# plot_start, plot_end = 140, 175
# offset_step = 6 * np.nanstd(lfp_native_1d[:, plot_start:plot_end])
# for idx, ch in enumerate(range(plot_start, plot_end)):
#     ax[0].plot(time_native, lfp_native_1d[:, ch] + idx * offset_step, linewidth=0.5, color='k')
# ax[0].axvline(0, color='red', linestyle='--', alpha=0.5)
# ax[0].set_yticks([idx * offset_step for idx in range(0, plot_end - plot_start, 5)])
# ax[0].set_yticklabels([f'ch{ch}' for ch in range(plot_start, plot_end, 5)])
# ax[0].set_title('Raw LFP stack')

# # Panel 2: ripple-band filtered, same channels, offset stack
# offset_step_r = 6 * np.nanstd(ripple_band[:, plot_start:plot_end])
# for idx, ch in enumerate(range(plot_start, plot_end)):
#     ax[1].plot(time_native, ripple_band[:, ch] + idx * offset_step_r, linewidth=0.5, color='darkblue')
# ax[1].axvline(0, color='red', linestyle='--', alpha=0.5)
# ax[1].set_yticks([idx * offset_step_r for idx in range(0, plot_end - plot_start, 5)])
# ax[1].set_yticklabels([f'ch{ch}' for ch in range(plot_start, plot_end, 5)])
# ax[1].set_title('Ripple-band (100-250 Hz) filtered LFP stack')

# # Panel 3: CSD
# im = ax[2].imshow(csd_sub.T, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto',
#                    extent=[time_native[0], time_native[-1], ch_end, ch_start])
# ax[2].axvline(0, color='k', linestyle='--', alpha=0.6)
# ax[2].set_xlabel('Time relative to ripple (s)')
# ax[2].set_ylabel('Channel')
# ax[2].set_title('CSD (smoothed)')
# plt.colorbar(im, ax=ax[2], label='CSD')

# plt.tight_layout()
# plt.show()


import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

data = '/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
n_channels = 384
chan_dist = 15
fs = 1000

ripple_time_s = 5000.27
ripple_sample = int(ripple_time_s * fs)
pad = 1000
start_time = ripple_sample - pad
end_time = ripple_sample + pad

file_size = os.path.getsize(data)
n_samples = file_size // (n_channels * 4)
lfp = np.memmap(data, dtype='float32', mode='r', shape=(n_samples, n_channels))

lfp_1d = (lfp[:, 0::2] + lfp[:, 1::2]) / 2.0
lfp_1d = lfp_1d[start_time:end_time, :].copy()

bad_channels = [118, 119, 120, 121, 122]  # extend as you confirm more
for ch in bad_channels:
    if 0 < ch < lfp_1d.shape[1] - 1:
        lfp_1d[:, ch] = (lfp_1d[:, ch-1] + lfp_1d[:, ch+1]) / 2

time = (np.arange(lfp_1d.shape[0]) - pad) / fs

# spatial smoothing before CSD
lfp_smooth = gaussian_filter1d(lfp_1d, sigma=3, axis=1)

csd = np.full_like(lfp_smooth, np.nan)
for i in range(1, lfp_smooth.shape[1] - 1):
    csd[:, i] = -(lfp_smooth[:, i-1] - 2*lfp_smooth[:, i] + lfp_smooth[:, i+1]) / chan_dist**2

ch_start, ch_end = 95, 180
csd_sub = csd[:, ch_start:ch_end]
limit = np.nanpercentile(np.abs(csd_sub), 99)

# --- CSD with LFP traces overlaid every 10th channel ---
fig, ax = plt.subplots(figsize=(16, 9))

im = ax.imshow(
    csd_sub.T, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto',
    extent=[time[0], time[-1], ch_end, ch_start]  # alpha removed, back to default (opaque)
)
ax.axvline(0, color='k', linestyle='--', alpha=0.6, linewidth=1)

# overlay every 10th channel's raw LFP trace, scaled and positioned at its own depth
overlay_channels = range(ch_start, ch_end, 10)
lfp_for_overlay = lfp_1d[:, ch_start:ch_end]  # use unsmoothed LFP for the overlay traces
trace_scale = 4.0 / np.nanstd(lfp_for_overlay)  # scale so traces span ~a few channels of vertical room

for ch in overlay_channels:
    trace = lfp_1d[:, ch] * trace_scale
    ax.plot(time, ch - trace, color='black', linewidth=0.7)
    ax.text(time[0] - 0.02, ch, f'{ch}', fontsize=7, va='center', ha='right')

ax.set_xlabel('Time relative to ripple (s)')
ax.set_ylabel('Channel')
ax.set_title(f'CSD with LFP overlay (every 10th channel), ripple @ {ripple_time_s}s')
plt.colorbar(im, ax=ax, label='CSD')
plt.tight_layout()
plt.show()
