import numpy as np
import spikeinterface.full as si
import spikeinterface.preprocessing as sp
from scipy import signal
from scipy.signal import decimate, iirnotch, filtfilt
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from pathlib import Path

# ─────────────────────────────────────────
# CONFIG — edit these
# ─────────────────────────────────────────
BIN_PATH = Path('/media/ben3X/(A)Apollo_Implant/processed/catgt/catgt_real_11-1_recording7_g0')
CA1_CHANNELS = list(range(0, 384))   # adjust to your CA1 channel range
FS_ORIG = 30000
FS = 1250
DS_FACTOR = FS_ORIG // FS
MIN_CHANNELS = 10
# ─────────────────────────────────────────

print("Loading recording...")
recording = si.read_spikeglx(BIN_PATH, stream_name='imec0.ap', load_sync_channel=False)
recording = sp.phase_shift(recording)
recording = sp.common_reference(recording, operator='median', reference='global')

raw = recording.get_traces(channel_ids=recording.channel_ids[CA1_CHANNELS])
gain = recording.get_property('gain_to_uV')[CA1_CHANNELS]
raw = raw * gain

print(f"Downsampling from {FS_ORIG}Hz to {FS}Hz...")
lfp = decimate(raw, DS_FACTOR, axis=0, zero_phase=True).astype(np.float32)

print("Notch filtering...")
for freq in [60, 120, 180, 240]:
    if freq < FS / 2:
        b, a = iirnotch(freq, Q=30, fs=FS)
        lfp = filtfilt(b, a, lfp, axis=0)

print(f"LFP shape: {lfp.shape}")

# ─────────────────────────────────────────
# RIPPLE DETECTION
# ─────────────────────────────────────────
def bandpass(data, low, high, fs, order=4):
    sos = signal.butter(order, [low/(fs/2), high/(fs/2)], btype='band', output='sos')
    return signal.sosfiltfilt(sos, data, axis=0)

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

print("Filtering...")
ripple_filtered = bandpass(lfp, 100, 250, FS)
sw_filtered     = bandpass(lfp, 4, 40, FS)
sw_zscore = (sw_filtered - sw_filtered.mean(axis=0)) / sw_filtered.std(axis=0)

envelope     = np.abs(signal.hilbert(ripple_filtered, axis=0))
env_mean     = envelope.mean(axis=0)
env_std      = envelope.std(axis=0)
shoulder_thr = env_mean + 2 * env_std
peak_thr     = env_mean + 4 * env_std

min_samples = int(0.015 * FS)
merge_gap   = int(0.040 * FS)

print("Detecting events per channel...")
channel_events = {ch: [] for ch in range(len(CA1_CHANNELS))}

for ch in range(len(CA1_CHANNELS)):
    above = envelope[:, ch] > shoulder_thr[ch]
    padded = np.concatenate([[0], above.astype(int), [0]])
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends   = np.where(diff == -1)[0]
    for s, e in zip(starts, ends):
        if (e - s) < min_samples:
            continue
        if np.max(envelope[s:e, ch]) < peak_thr[ch]:
            continue
        if np.min(sw_zscore[s:e, ch]) >= -2:
            continue
        channel_events[ch].append((s, e))
    channel_events[ch] = merge_events(channel_events[ch], merge_gap)

# Cross-channel validation
print("Cross-channel validation...")
all_events = [(s, e, ch) for ch, evs in channel_events.items() for s, e in evs]
all_events.sort(key=lambda x: x[0])

validated = []
i = 0
while i < len(all_events):
    s, e, ch = all_events[i]
    overlapping_chs = {ch}
    group_end = e
    for j in range(i + 1, len(all_events)):
        s2, e2, ch2 = all_events[j]
        if s2 > group_end:
            break
        overlapping_chs.add(ch2)
        group_end = max(group_end, e2)
    if len(overlapping_chs) >= MIN_CHANNELS:
        validated.append({
            'start_sample': s,
            'end_sample':   group_end,
            'start_time':   s / FS,
            'end_time':     group_end / FS,
            'duration_ms':  (group_end - s) / FS * 1000,
            'n_channels':   len(overlapping_chs),
            'channels':     sorted(overlapping_chs)
        })
    i += 1

print(f"Found {len(validated)} validated ripples")

# ─────────────────────────────────────────
# SCROLLABLE PLOT
# ─────────────────────────────────────────
def plot_ripples(lfp_data, ripple_filt, ripples, fs=FS, window_sec=4):
    if not ripples:
        print("No ripples to plot!")
        return

    half = int(window_sec / 2 * fs)  # samples on each side of event center
    current_idx = [0]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    plt.subplots_adjust(bottom=0.25)

    def draw(idx):
        r = ripples[idx]
        onset  = r['start_sample']
        offset = r['end_sample']
        center = (onset + offset) // 2

        # Center the window on the event
        start = max(0, center - half)
        stop  = min(lfp_data.shape[0], center + half)
        t = np.arange(start, stop) / fs

        # Pick a representative channel (middle of positive channels)
        chs = r['channels']
        rep_ch = chs[len(chs) // 2]

        axes[0].cla()
        axes[0].plot(t, lfp_data[start:stop, rep_ch], 'b', lw=0.6)
        axes[0].axvspan(onset/fs, offset/fs, color='red', alpha=0.3, label='ripple')
        axes[0].set_ylabel('Raw LFP (uV)')
        axes[0].set_title(f'Ripple {idx+1}/{len(ripples)}  |  '
                          f't={onset/fs:.3f}s  |  '
                          f'dur={r["duration_ms"]:.1f}ms  |  '
                          f'{r["n_channels"]} channels')
        axes[0].legend(loc='upper right')

        axes[1].cla()
        axes[1].plot(t, ripple_filt[start:stop, rep_ch], 'k', lw=0.6)
        axes[1].axvspan(onset/fs, offset/fs, color='red', alpha=0.3)
        axes[1].set_ylabel('Ripple band (100-250Hz)')
        axes[1].set_xlabel('Time (s)')

        fig.canvas.draw_idle()

    ax_prev = plt.axes([0.3,  0.08, 0.15, 0.05])
    ax_next = plt.axes([0.55, 0.08, 0.15, 0.05])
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