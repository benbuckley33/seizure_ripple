import numpy as np
import scipy.io
from scipy import signal
from scipy.signal import resample, iirnotch, filtfilt
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from pathlib import Path
import json

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
MAT_PATH  = '/media/ben3X/(C)LFP_Ripples/Raw/D010-C/testing4.mat'
SAVE_PATH = '/media/ben3X/(C)LFP_Ripples'
LFP_CH    = 1        # which LabChart channel index to run detection on (0-indexed)
FS_TARGET = 1000      # downsample to 1kHz
REPROCESS = True
# ─────────────────────────────────────────

if REPROCESS:

    print("Loading .mat file...")
    mat  = scipy.io.loadmat(MAT_PATH)
    data = mat['data'].flatten()

    start = int(mat['datastart'][LFP_CH, 0]) - 1  # MATLAB 1-indexed
    end   = int(mat['dataend'][LFP_CH, 0])   - 1
    FS_ORIG = float(mat['samplerate'][LFP_CH, 0])

    raw = data[start:end].astype(np.float32) * 1e6  # V -> uV
    raw = raw[:, np.newaxis]                         # (n_samples, 1)
    print(f"Loaded channel {LFP_CH}: {raw.shape}, fs={FS_ORIG}Hz, "
          f"range={raw.min():.1f} to {raw.max():.1f} uV")

    # Downsample to 1kHz
    print(f"Resampling {FS_ORIG}Hz -> {FS_TARGET}Hz...")
    n_target = int(round(raw.shape[0] * FS_TARGET / FS_ORIG))
    lfp = resample(raw, n_target, axis=0).astype(np.float32)
    FS  = FS_TARGET
    print(f"LFP shape: {lfp.shape}")

    # Notch filter 60Hz harmonics
    print("Notch filtering...")
    for freq in [60, 120, 180, 240, 300, 360, 420, 480]:
        if freq < FS / 2:
            b, a = iirnotch(freq, Q=30, fs=FS)
            lfp  = filtfilt(b, a, lfp, axis=0)

    # Bandpass filters
    print("Bandpass filtering...")
    def bandpass(data, low, high, fs, order=4):
        sos = signal.butter(order, [low / (fs/2), high / (fs/2)], btype='band', output='sos')
        return signal.sosfiltfilt(sos, data, axis=0)

    ripple_filtered = bandpass(lfp, 100, 250, FS).astype(np.float32)
    sw_filtered     = bandpass(lfp,   4,  40, FS).astype(np.float32)
    sw_zscore       = ((sw_filtered - sw_filtered.mean(axis=0)) /
                        sw_filtered.std(axis=0)).astype(np.float32)

    # ─────────────────────────────────────
    # RIPPLE DETECTION — single channel
    # ─────────────────────────────────────
    print("Detecting ripples...")
    envelope     = np.abs(signal.hilbert(ripple_filtered[:, 0])).astype(np.float32)
    env_mean     = envelope.mean()
    env_std      = envelope.std()
    shoulder_thr = env_mean + 2 * env_std
    peak_thr     = env_mean + 4 * env_std

    min_samples = int(0.015 * FS)  # 15ms
    merge_gap   = int(0.040 * FS)  # 40ms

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

    above  = envelope > shoulder_thr
    padded = np.concatenate([[0], above.astype(int), [0]])
    diff   = np.diff(padded)
    starts = np.where(diff ==  1)[0]
    ends   = np.where(diff == -1)[0]

    raw_events = []
    for s, e in zip(starts, ends):
        if (e - s) < min_samples:
            continue
        if np.max(envelope[s:e]) < peak_thr:
            continue
        if np.min(sw_zscore[s:e, 0]) >= -2:
            continue
        raw_events.append((s, e))

    raw_events = merge_events(raw_events, merge_gap)

    validated = []
    for s, e in raw_events:
        validated.append({
            'start_sample': int(s),
            'end_sample':   int(e),
            'start_time':   float(s / FS),
            'end_time':     float(e / FS),
            'duration_ms':  float((e - s) / FS * 1000),
        })

    print(f"Found {len(validated)} ripples")

    # Save
    print("Saving...")
    np.save(SAVE_PATH + 'lfp.npy',             lfp)
    np.save(SAVE_PATH + 'ripple_filtered.npy', ripple_filtered)
    np.save(SAVE_PATH + 'fs.npy',              np.array([FS]))
    with open(SAVE_PATH + 'validated_ripples.json', 'w') as f:
        json.dump(validated, f)
    print("Done!")

else:
    print("Loading preprocessed data...")
    lfp             = np.load(SAVE_PATH + 'lfp.npy')
    ripple_filtered = np.load(SAVE_PATH + 'ripple_filtered.npy')
    FS              = int(np.load(SAVE_PATH + 'fs.npy')[0])
    with open(SAVE_PATH + 'validated_ripples.json') as f:
        validated = json.load(f)
    print(f"Loaded: lfp={lfp.shape}, {len(validated)} ripples")

# ─────────────────────────────────────────
# SCROLLABLE PLOT
# ─────────────────────────────────────────
def plot_ripples(lfp_data, ripple_filt, ripples, fs, window_sec=4):
    if not ripples:
        print("No ripples found!")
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
        stop   = min(lfp_data.shape[0], center + half)
        t      = np.arange(start, stop) / fs

        axes[0].cla()
        axes[0].plot(t, lfp_data[start:stop, 0], 'b', lw=0.6)
        axes[0].axvspan(onset/fs, offset/fs, color='red', alpha=0.3, label='ripple')
        axes[0].set_ylabel('LFP (uV)')
        axes[0].set_title(
            f'Ripple {idx+1}/{len(ripples)}  |  '
            f't={onset/fs:.3f}s  |  '
            f'dur={r["duration_ms"]:.1f}ms'
        )
        axes[0].legend(loc='upper right')

        axes[1].cla()
        axes[1].plot(t, ripple_filt[start:stop, 0], 'k', lw=0.6)
        axes[1].axvspan(onset/fs, offset/fs, color='red', alpha=0.3)
        axes[1].set_ylabel('Ripple band (100-250Hz)')
        axes[1].set_xlabel('Time (s)')

        fig.canvas.draw_idle()

    ax_prev  = plt.axes([0.30, 0.08, 0.15, 0.05])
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