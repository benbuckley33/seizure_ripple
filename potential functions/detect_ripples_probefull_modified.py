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

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
BIN_PATH    = Path('/media/ben_npx/real_11-1_recording7_g0/real_11-1_recording7_g0_imec1')
SAVE_PATH   = '/media/ben3X/(A)Apollo_Implant/processed/imec1/'
CA1_CHANNELS = list(range(0, 100))
FS_ORIG     = 29999.389958158998
FS_TARGET   = 1000
MIN_CHANNELS = 10
REPROCESS   = True   # set to False to skip loading/filtering and use saved data
# ─────────────────────────────────────────

if REPROCESS:

    print("Loading recording...")
    recording = si.read_spikeglx(BIN_PATH, stream_name='imec1.ap', load_sync_channel=False)
    recording = sp.phase_shift(recording)
    recording = sp.common_reference(recording, operator='median', reference='global')

    raw = recording.get_traces(channel_ids=recording.channel_ids[CA1_CHANNELS])
    gain = recording.get_property('gain_to_uV')[CA1_CHANNELS]
    raw = raw * gain

    # Downsample to exactly 1kHz using resample
    print(f"Resampling from {FS_ORIG:.2f}Hz to {FS_TARGET}Hz...")
    n_samples_target = int(round(raw.shape[0] * FS_TARGET / FS_ORIG))
    from scipy.signal import resample
    lfp = resample(raw, n_samples_target, axis=0).astype(np.float32)
    FS  = FS_TARGET
    print(f"LFP shape: {lfp.shape}")

    # Notch filter 60Hz harmonics
    print("Notch filtering...")
    for freq in [60, 120, 180, 240]:
        if freq < FS / 2:
            b, a = iirnotch(freq, Q=30, fs=FS)
            lfp = filtfilt(b, a, lfp, axis=0)

    # Bandpass filters
    print("Bandpass filtering...")
    def bandpass(data, low, high, fs, order=4):
        sos = signal.butter(order, [low/(fs/2), high/(fs/2)], btype='band', output='sos')
        return signal.sosfiltfilt(sos, data, axis=0)

    ripple_filtered = bandpass(lfp, 100, 250, FS).astype(np.float32)
    sw_filtered     = bandpass(lfp, 4, 40,   FS).astype(np.float32)
    sw_zscore       = ((sw_filtered - sw_filtered.mean(axis=0)) /
                       sw_filtered.std(axis=0)).astype(np.float32)

    # ─────────────────────────────────────
    # RIPPLE DETECTION
    # ─────────────────────────────────────
    envelope     = np.abs(signal.hilbert(ripple_filtered, axis=0)).astype(np.float32)
    env_mean     = envelope.mean(axis=0)
    env_std      = envelope.std(axis=0)
    shoulder_thr = env_mean + 2 * env_std
    peak_thr     = env_mean + 4 * env_std

    min_samples = int(0.015 * FS)   # 15ms
    merge_gap   = int(0.040 * FS)   # 40ms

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

    print("Detecting events per channel...")
    channel_events = {ch: [] for ch in range(len(CA1_CHANNELS))}

    for ch in range(len(CA1_CHANNELS)):
        above  = envelope[:, ch] > shoulder_thr[ch]
        padded = np.concatenate([[0], above.astype(int), [0]])
        diff   = np.diff(padded)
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

    # Cross-channel validation — proper grouping
    print("Cross-channel validation...")
    all_events = [(s, e, ch) for ch, evs in channel_events.items() for s, e in evs]
    all_events.sort(key=lambda x: x[0])

    validated = []
    used = set()

    for i, (s, e, ch) in enumerate(all_events):
        if i in used:
            continue
        group_start = s
        group_end   = e
        overlapping_chs = {ch}
        used.add(i)

        changed = True
        while changed:
            changed = False
            for j, (s2, e2, ch2) in enumerate(all_events):
                if j in used:
                    continue
                if s2 <= group_end and e2 >= group_start:
                    overlapping_chs.add(ch2)
                    group_start = min(group_start, s2)
                    group_end   = max(group_end,   e2)
                    used.add(j)
                    changed = True

        if len(overlapping_chs) >= MIN_CHANNELS:
            validated.append({
                'start_sample': group_start,
                'end_sample':   group_end,
                'start_time':   group_start / FS,
                'end_time':     group_end   / FS,
                'duration_ms':  (group_end - group_start) / FS * 1000,
                'n_channels':   len(overlapping_chs),
                'channels':     sorted(overlapping_chs)
            })

    print(f"Found {len(validated)} validated ripples")

    # Save
    print("Saving processed data...")
    np.save(SAVE_PATH + 'lfp.npy',             lfp)
    np.save(SAVE_PATH + 'ripple_filtered.npy', ripple_filtered)
    np.save(SAVE_PATH + 'fs.npy',              np.array([FS]))
    
    validated_serializable = []
    for r in validated:
        validated_serializable.append({
            'start_sample': int(r['start_sample']),
            'end_sample':   int(r['end_sample']),
            'start_time':   float(r['start_time']),
            'end_time':     float(r['end_time']),
            'duration_ms':  float(r['duration_ms']),
            'n_channels':   int(r['n_channels']),
            'channels':     [int(c) for c in r['channels']]
        })
    with open(SAVE_PATH + 'validated_ripples.json', 'w') as f:
        json.dump(validated_serializable, f)
    print("Saved!")

else:
    # ─────────────────────────────────────
    # FAST RELOAD
    # ─────────────────────────────────────
    print("Loading preprocessed data...")
    lfp             = np.load(SAVE_PATH + 'lfp.npy')
    ripple_filtered = np.load(SAVE_PATH + 'ripple_filtered.npy')
    FS              = int(np.load(SAVE_PATH + 'fs.npy')[0])
    with open(SAVE_PATH + 'validated_ripples.json') as f:
        validated = json.load(f)
    print(f"Loaded! lfp={lfp.shape}, {len(validated)} ripples")

# ─────────────────────────────────────────
# SCROLLABLE PLOT
# ─────────────────────────────────────────
def plot_ripples(lfp_data, ripple_filt, ripples, fs, window_sec=4):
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
        
        start  = max(0, center - half)
        stop   = min(lfp_data.shape[0], center + half)
        t      = np.arange(start, stop) / fs

        # Representative channel: middle of detected channels
        chs    = r['channels']
        rep_ch = chs[len(chs) // 2]
        # Map local index back to original CA1 channel number
        orig_ch = CA1_CHANNELS[rep_ch]

        axes[0].cla()
        axes[0].plot(t, lfp_data[start:stop, rep_ch], 'b', lw=0.6)
        axes[0].axvspan(onset/fs, offset/fs, color='red', alpha=0.3, label='ripple')
        axes[0].set_ylabel('Raw LFP (uV)')
        axes[0].set_title(
            f'Ripple {idx+1}/{len(ripples)}  |  '
            f't={onset/fs:.3f}s  |  '
            f'dur={r["duration_ms"]:.1f}ms  |  '
            f'{r["n_channels"]} channels  |  '
            f'plotting ch {orig_ch}'
        )
        axes[0].legend(loc='upper right')

        axes[1].cla()
        axes[1].plot(t, ripple_filt[start:stop, rep_ch], 'k', lw=0.6)
        axes[1].axvspan(onset/fs, offset/fs, color='red', alpha=0.3)
        axes[1].set_ylabel('Ripple band (100-250Hz)')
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