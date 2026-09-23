import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import sosfiltfilt, butter
from scipy.stats import zscore

# Keep text as editable text in the SVG (instead of converting to paths)
plt.rcParams['svg.fonttype'] = 'none'

# =====================================================================
# Settings
# =====================================================================
data = '/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
#'/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'          # same raw file you pass to get_ripples
base_save_path = '/media/ben3X/(E)HPC_Acute'   # same base_save_path as get_ripples
animal = 'E023'
n_channels = 384
hip_ch = (130, 160)                      # (first, last) hippocampal channel, inclusive

rip_std = 5          # threshold (z-score) -> loads ripples5.npy
ripple_idx = 0       # which detected ripple to plot (None = random)
window = 500         # samples of context to show (ms at fs=1000), centered on ripple
fs = 1000
bin_time = 0.025     # envelope smoothing window (s), same as get_ripples

# =====================================================================
# Load detected ripples + raw LFP
# =====================================================================
ripples_path = f'{base_save_path}/Processed/{animal}/sens_analysis/ripples{rip_std}.npy'
ripples = np.load(ripples_path, allow_pickle=True)

n_samples = os.path.getsize(data) // (n_channels * 4)
lfp = np.memmap(data, dtype='float32', mode='r', shape=(n_samples, n_channels))
hip_channels = np.arange(hip_ch[0], hip_ch[1] + 1)

if ripple_idx is None:
    ripple_idx = np.random.randint(len(ripples))
start, end = int(ripples[ripple_idx][0]), int(ripples[ripple_idx][1])

# Window centered on the ripple, clipped to the recording
center = (start + end) // 2
w_start = max(0, center - window // 2)
w_end = min(n_samples, center + window // 2)

# =====================================================================
# Filtering helpers (same as get_ripples)
# =====================================================================
sos = butter(4, [100, 250], btype='bandpass', output='sos', fs=fs)

def envelope_amplitude(filt_lfp, bin_time):
    win_samples = int(round(fs * bin_time))
    kernel = np.ones(win_samples) / win_samples
    smoothed = np.convolve(np.abs(filt_lfp), kernel, mode='same')
    return zscore(smoothed)

# =====================================================================
# Pick best channel (highest mean |ripple band| during the event)
# =====================================================================
pad = 500  # padding to limit filter edge effects on the short snippet
p_start, p_end = max(0, start - pad), min(n_samples, end + pad)
snippet_band = sosfiltfilt(sos, lfp[p_start:p_end, hip_channels], axis=0)
ev_band = snippet_band[start - p_start:end - p_start]
best_pos = np.argmax(np.mean(np.abs(ev_band), axis=0))
best_channel = hip_channels[best_pos]
print(f'Best channel: {best_channel}')

# =====================================================================
# Compute traces for that channel over the full recording, so the
# z-score matches the one used for detection
# =====================================================================
raw = np.asarray(lfp[:, best_channel])
band = sosfiltfilt(sos, raw)
env = envelope_amplitude(band, bin_time)

t = np.arange(w_start, w_end) / fs
sl = slice(w_start, w_end)

# =====================================================================
# Plot
# =====================================================================
fig, axes = plt.subplots(3, 1, figsize=(6, 6), sharex=True)

axes[0].plot(t, raw[sl], color='#2196f3', lw=0.8)
axes[0].set_ylabel('Raw LFP (uV)')
axes[0].set_title(f'{animal} | ch {best_channel} | ripple {ripple_idx}')

axes[1].plot(t, band[sl], color='#0d47a1', lw=0.8)
axes[1].set_ylabel('100-250 Hz (uV)')

axes[2].plot(t, env[sl], color='#26c6da', lw=1)
axes[2].axhline(rip_std, color='r', linestyle='--', lw=1, label=f'Threshold ({rip_std} SD)')
axes[2].set_ylabel('Envelope (z-score)')
axes[2].set_xlabel('Time (s)')
axes[2].legend(frameon=False, loc='upper right')

for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)

fig.tight_layout()
plt.show()
out_dir = f'{base_save_path}/Figures/{animal}'
os.makedirs(out_dir, exist_ok=True)
out_path = f'{out_dir}/example_ripple_{rip_std}SD.svg'
fig.savefig(out_path, format='svg')
plt.close(fig)
print(f'Saved to {out_path}')