#This also looks like a good ripple detection algorithm. Will need to collapse these at some point.

import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt, hilbert
from scipy.ndimage import label
import matplotlib.pyplot as plt

# --- Load data ---
mat = scipy.io.loadmat('/media/ben3X/(C)LFP_Ripples/Raw/D010-C/testing4.mat')
channel_names = [k for k in mat.keys() if not k.startswith('_')]
hpc_data = mat[channel_names[13]].squeeze()
ctx_data = mat[channel_names[12]].squeeze()

fs = 2000

# --- Bandpass filter ---
def bandpass(data, low, high, fs, order=4):
    nyq = fs / 2
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, data)

# --- Step 1: Ripple envelope + threshold ---
ripple_filtered = bandpass(hpc_data, 100, 250, fs)
envelope = np.abs(hilbert(ripple_filtered))
envelope_mean = np.mean(envelope)
envelope_std = np.std(envelope)
shoulder_threshold = envelope_mean + 2 * envelope_std
peak_threshold = envelope_mean + 4 * envelope_std
above_shoulder = envelope > shoulder_threshold
labeled, n_events = label(above_shoulder)
print(f"Found {n_events} candidate events after threshold")

# --- Step 2: Duration + peak threshold ---
min_samples = int(0.015 * fs)
valid_duration = []
for i in range(1, n_events + 1):
    event_samples = np.where(labeled == i)[0]
    if len(event_samples) >= min_samples and np.max(envelope[event_samples]) > peak_threshold:
        valid_duration.append(event_samples)
print(f"Found {len(valid_duration)} events after duration threshold")

# --- Step 3: Sharp wave coincidence ---
sw_filtered = bandpass(hpc_data, 4, 40, fs)
sw_zscore = (sw_filtered - np.mean(sw_filtered)) / np.std(sw_filtered)
valid_sw = []
for event_samples in valid_duration:
    if np.min(sw_zscore[event_samples]) < -2:
        valid_sw.append(event_samples)
print(f"Found {len(valid_sw)} events after sharp wave coincidence check")

# --- Step 4: Noise rejection ---
ctx_filtered = bandpass(ctx_data, 100, 250, fs)
ctx_envelope = np.abs(hilbert(ctx_filtered))
ctx_mean = np.mean(ctx_envelope)
ctx_std = np.std(ctx_envelope)
noise_threshold = ctx_mean + 3 * ctx_std
valid_clean = []
for event_samples in valid_sw:
    if np.max(ctx_envelope[event_samples]) < noise_threshold:
        valid_clean.append(event_samples)
print(f"Found {len(valid_clean)} events after noise rejection")

# --- Step 5: Merge events < 40ms apart ---
merge_gap = int(0.040 * fs)
merged = []
if valid_clean:
    current = valid_clean[0]
    for next_event in valid_clean[1:]:
        gap = next_event[0] - current[-1]
        if gap < merge_gap:
            current = np.arange(current[0], next_event[-1] + 1)
        else:
            merged.append(current)
            current = next_event
    merged.append(current)
print(f"Found {len(merged)} events after merging")

# --- Plot ---
context = int(0.5 * fs)
for idx, event_samples in enumerate(merged):
    onset = event_samples[0]
    offset = event_samples[-1]
    start = max(0, onset - context)
    stop = min(len(hpc_data), offset + context)
    t = np.arange(start, stop) / fs

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(t, hpc_data[start:stop], 'b', linewidth=0.8)
    axes[0].axvspan(onset/fs, offset/fs, color='red', alpha=0.3)
    axes[0].set_ylabel('Raw LFP')
    axes[0].set_title(f'Ripple {idx+1}: {onset/fs:.3f}s — {offset/fs:.3f}s')

    axes[1].plot(t, ripple_filtered[start:stop], 'k', linewidth=0.8, alpha=0.7)
    axes[1].plot(t, envelope[start:stop], 'r', linewidth=1.5)
    axes[1].axhline(shoulder_threshold, color='r', linestyle='--', alpha=0.5, label='shoulder')
    axes[1].axhline(peak_threshold, color='r', linestyle='-', alpha=0.5, label='peak')
    axes[1].axvspan(onset/fs, offset/fs, color='red', alpha=0.3)
    axes[1].set_ylabel('Ripple band (100-250Hz)')
    axes[1].legend()

    axes[2].plot(t, sw_zscore[start:stop], 'g', linewidth=0.8)
    axes[2].axhline(-2, color='g', linestyle='--', alpha=0.5, label='SW threshold')
    axes[2].axvspan(onset/fs, offset/fs, color='red', alpha=0.3)
    axes[2].set_ylabel('SW band zscore (4-40Hz)')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f'ripple_{idx+1}.png', dpi=150)
    plt.close()

print("Done! Saved ripple plots.")

import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import numpy as np

# How much to show at once (in seconds)
window_sec = 10
window_samples = window_sec * fs

fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
plt.subplots_adjust(bottom=0.2)

t = np.arange(len(hpc_data)) / fs

# Initial plot
l1, = axes[0].plot(t[:window_samples], hpc_data[:window_samples], 'b', linewidth=0.5)
l2, = axes[1].plot(t[:window_samples], ripple_filtered[:window_samples], 'k', linewidth=0.5)

axes[0].set_ylabel('Raw LFP')
axes[1].set_ylabel('Ripple band (100-250Hz)')
axes[1].set_xlabel('Time (s)')

# Scrollbar
ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03])
slider = widgets.Slider(ax_slider, 'Time (s)', 0, len(hpc_data)/fs - window_sec, valinit=0)

def update(val):
    start = int(slider.val * fs)
    stop = start + window_samples
    l1.set_xdata(t[start:stop])
    l1.set_ydata(hpc_data[start:stop])
    l2.set_xdata(t[start:stop])
    l2.set_ydata(ripple_filtered[start:stop])
    axes[0].set_xlim(t[start], t[stop])
    axes[1].set_xlim(t[start], t[stop])
    axes[0].relim(); axes[0].autoscale_view(scalex=False)
    axes[1].relim(); axes[1].autoscale_view(scalex=False)
    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()
