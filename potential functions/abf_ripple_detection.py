import pyabf
import numpy as np
import spikeinterface.full as si
import spikeinterface.preprocessing as sp
from scipy import signal
from scipy.signal import decimate, iirnotch, filtfilt
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from pathlib import Path
import json
import math


abf = pyabf.ABF('/media/ben3X/(C)LFP_Ripples/C014_Cortical.abf')
abf.setSweep(sweepNumber = 0, channel = 1)
lfp_raw = abf.sweepY
FS_ORIG = abf.dataRate
print(f"Sample rate: {FS_ORIG} Hz, Duration: {len(lfp_raw)/FS_ORIG:.1f}s, Units: {abf.sweepUnitsY}")

FS_TARGET = 1000
n_samples_target = int(round(len(lfp_raw)* FS_TARGET/FS_ORIG))
lfp = signal.resample(lfp_raw, n_samples_target).astype(np.float32)
FS = FS_TARGET
print(f"Resampled shape: {lfp.shape}")


# NOTCH FILTER (remove 60 Hz electrical noise + harmonics)
# ─────────────────────────────────────────
# Power line noise at 60Hz (US) creates artefacts at 60, 120, 180, 240 Hz.
# iirnotch makes a very narrow band-stop filter at exactly that frequency.
# Q=30 controls how narrow — higher Q = narrower notch.
for freq in [60, 120, 180, 240]:
    if freq < FS / 2:   # can't filter above Nyquist (half sample rate)
        b, a = iirnotch(freq, Q=30, fs=FS)
        lfp = filtfilt(b, a, lfp)   # filtfilt applies filter forwards AND backwards to avoid phase shift








# ─────────────────────────────────────────
# BANDPASS FILTERS
# ─────────────────────────────────────────
# We make two filtered versions of the signal:
#
# 1) ripple_filtered: 100-250 Hz — isolates the high-frequency ripple oscillation
# 2) sw_filtered: 4-40 Hz — isolates the sharp wave (slow negative deflection
#    that should accompany a real ripple). This helps reject false positives.

def bandpass(data, low, high, fs, order=4):
    # Butterworth bandpass filter, applied with sosfiltfilt (zero phase, more stable than b/a form)
    sos = signal.butter(order, [low/(fs/2), high/(fs/2)], btype='band', output='sos')
    return signal.sosfiltfilt(sos, data)

ripple_filtered = bandpass(lfp, 100, 250, FS).astype(np.float32)
sw_filtered     = bandpass(lfp, 4, 40, FS).astype(np.float32)

# Z-score the sharp wave band so our threshold is in units of standard deviations
# (makes it comparable regardless of signal amplitude)
sw_zscore = (sw_filtered - sw_filtered.mean()) / sw_filtered.std()

# ─────────────────────────────────────────
# RIPPLE DETECTION
# ─────────────────────────────────────────
# Strategy:
#   1. Compute the Hilbert envelope of the ripple-band signal
#      (envelope = smooth curve tracking the amplitude of the oscillation)
#   2. Set two thresholds:
#      - shoulder_thr: mean + 2SD  — event must START above this
#      - peak_thr:     mean + 4SD  — event must have at LEAST ONE peak above this
#   3. Require a sharp wave to be present (sw_zscore dips below -2)
#   4. Merge events that are very close together (probably the same ripple)

envelope     = np.abs(signal.hilbert(ripple_filtered)).astype(np.float32)
env_mean     = envelope.mean()
env_std      = envelope.std()
shoulder_thr = env_mean + 2 * env_std
peak_thr     = env_mean + 4 * env_std

min_samples = int(0.015 * FS)   # ripple must be at least 15ms long
merge_gap   = int(0.040 * FS)   # merge events within 40ms of each other

def merge_events(events, gap):
    if not events:
        return []
    merged = [list(events[0])]
    for s, e in events[1:]:
        if s - merged[-1][1] < gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]

# Find all continuous stretches where envelope exceeds shoulder threshold
above  = envelope > shoulder_thr
padded = np.concatenate([[0], above.astype(int), [0]])
diff   = np.diff(padded)
starts = np.where(diff == 1)[0]
ends   = np.where(diff == -1)[0]

events = []
for s, e in zip(starts, ends):
    if (e - s) < min_samples:          # too short
        continue
    if np.max(envelope[s:e]) < peak_thr:   # never got high enough
        continue
    if np.min(sw_zscore[s:e]) >= -2:       # no sharp wave present
        continue
    events.append((s, e))

events = merge_events(events, merge_gap)

validated = []
for s, e in events:
    validated.append({
        'start_sample': int(s),
        'end_sample':   int(e),
        'start_time':   float(s / FS),
        'end_time':     float(e / FS),
        'duration_ms':  float((e - s) / FS * 1000),
    })

print(f"Found {len(validated)} candidate ripples")

# ─────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────
SAVE_PATH = '/media/ben3X/(C)LFP_Ripples/'
np.save(SAVE_PATH + 'lfp.npy', lfp)
np.save(SAVE_PATH + 'ripple_filtered.npy', ripple_filtered)
with open(SAVE_PATH + 'validated_ripples.json', 'w') as f:
    json.dump(validated, f)
print("Saved!")

# ─────────────────────────────────────────
# SCROLLABLE PLOT
# ─────────────────────────────────────────
def plot_ripples(lfp_data, ripple_filt, ripples, fs, window_sec=.2):
    if not ripples:
        print("No ripples to plot!")
        return

    half        = int(window_sec / 2 * fs)
    current_idx = [0]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    plt.subplots_adjust(bottom=0.25)

    def draw(idx):
        r      = ripples[idx]
        onset  = r['start_sample']
        offset = r['end_sample']
        center = (onset + offset) // 2
        start  = max(0, center - half)
        stop   = min(len(lfp_data), center + half)
        t      = np.arange(start, stop) / fs

        axes[0].cla()
        axes[0].plot(t, lfp_data[start:stop], 'b', lw=0.6)
        axes[0].axvspan(onset/fs, offset/fs, color='red', alpha=0.3, label='ripple')
        axes[0].set_ylabel(f'LFP ({abf.sweepUnitsY})')
        axes[0].set_title(
            f'Ripple {idx+1}/{len(ripples)}  |  '
            f't={onset/fs:.3f}s  |  '
            f'dur={r["duration_ms"]:.1f}ms'
        )
        axes[0].legend(loc='upper right')
        axes[0].set_xlim(start/fs, stop/fs)

        axes[1].cla()
        axes[1].plot(t, ripple_filt[start:stop], 'k', lw=0.6)
        axes[1].axvspan(onset/fs, offset/fs, color='red', alpha=0.3)
        axes[1].set_ylabel('Ripple band (100-250 Hz)')
        axes[1].set_xlabel('Time (s)')
        fig.canvas.draw_idle()

    ax_prev  = plt.axes([0.3,  0.08, 0.15, 0.05])
    ax_next  = plt.axes([0.55, 0.08, 0.15, 0.05])
    btn_prev = widgets.Button(ax_prev, '← Previous')
    btn_next = widgets.Button(ax_next, 'Next →')

    def next_r(event):
        if current_idx[0] < len(ripples) - 1:
            current_idx[0] += 1
            draw(current_idx[0])

    def prev_r(event):
        if current_idx[0] > 0:
            current_idx[0] -= 1
            draw(current_idx[0])

    btn_next.on_clicked(next_r)
    btn_prev.on_clicked(prev_r)
    draw(0)
    plt.show()

plot_ripples(lfp, ripple_filtered, validated, fs=FS, window_sec=4)