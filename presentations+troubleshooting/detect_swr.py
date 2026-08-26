import numpy as np
from scipy import signal
from scipy.signal import resample, iirnotch, filtfilt
import json
from pathlib import Path

def detect_swr(lfp, cortical_ch, num_channels, fs, save_path,  fs_target = 1000, notch = False):
    save_path = Path(save_path)
    save_path.mkdir(parents = True, exist_ok = True)
    np.save(save_path / 'lfp_raw.npy', lfp)

    # Downsample to 1kHz
    print(f"Resampling {fs}Hz -> {fs_target} Hz...")
    target_samples = int(round(lfp.shape[0] * fs_target / fs))
    lfp = resample(lfp, target_samples, axis=0).astype(np.float32)
    fs  = fs_target
    print(f"LFP shape: {lfp.shape}")

    #Filter out 60 Hz if there is significant 60 Hz noise
    if notch:
        print("Notch filtering...")
        for freq in [60, 120, 180, 240, 300, 360, 420, 480]:
            if freq < fs / 2:
                b, a = iirnotch(freq, Q=30, fs=fs)
                lfp  = filtfilt(b, a, lfp, axis=0)

    # Bandpass filters
    print("Bandpass filtering...")
    def bandpass(data, low, high, fs, order=4):
        sos = signal.butter(order, [low / (fs/2), high / (fs/2)], btype='band', output='sos')
        return signal.sosfiltfilt(sos, data, axis=0)

    ripple_filtered = bandpass(lfp[:,:num_channels], 100, 250, fs).astype(np.float32)
    ripple_zscore = ((ripple_filtered - ripple_filtered.mean(axis = 0)) / 
                        ripple_filtered.std(axis = 0)).astype(np.float32)
    sw_filtered     = bandpass(lfp[:,:num_channels],   4,  40, fs).astype(np.float32)
    sw_zscore       = ((sw_filtered - sw_filtered.mean(axis=0)) /
                        sw_filtered.std(axis=0)).astype(np.float32)

    # ─────────────────────────────────────
    # RIPPLE DETECTION
    # ─────────────────────────────────────
    print("Detecting ripples...")


    min_samples = int(0.015 * fs) 
    merge_gap   = int(0.040 * fs)  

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


    channel_events = {}
    for ch in range(num_channels): 
        envelope     = np.abs(signal.hilbert(ripple_filtered[:, ch])).astype(np.float32)
        env_mean     = envelope.mean()
        env_std      = envelope.std()
        shoulder_thr = env_mean + 2 * env_std
        peak_thr     = env_mean + 4 * env_std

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
            if np.min(sw_zscore[s:e,ch]) >= -2:
                continue
            raw_events.append((s, e))

        channel_events[ch] = merge_events(raw_events, merge_gap)

#Reject events that have concurrent high frequncy noise in the cortex:
    hfo_cortex = bandpass(lfp[:, cortical_ch], 100, 499, fs).astype(np.float32)
    env_cortex = np.abs(signal.hilbert(hfo_cortex)).astype(np.float32)
    cortex_mean = env_cortex.mean()
    cortex_std = env_cortex.std()
    cort_thresh = cortex_mean + 3 * cortex_std

    def has_cortical_hfo(start, end):
        return np.max(env_cortex[start:end]) > cort_thresh

    # Filter channel_events
    channel_events = {
        ch: [
            (s, e) for s, e in evs
            if not has_cortical_hfo(s, e)
        ]
        for ch, evs in channel_events.items()
    }
    n_rejected = sum(len(evs) for evs in channel_events.values())
    print(f"  Events remaining after cortical rejection: {n_rejected}")

    min_channels = 10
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

        if num_channels >= min_channels:
            changed = True
            while changed:
                changed = False
                for j, (s2, e2, ch2) in enumerate(all_events):
                    if j in used:
                        continue
                    if s2 <= group_end and e2 >= group_start:
                        overlapping_chs.add(ch2)
                        group_start = min(group_start, s2)
                        group_end   = max(group_end, e2)
                        used.add(j)
                        changed = True
            if len(overlapping_chs) < min_channels:
                continue  

        event = {
            'start_sample': int(group_start),
            'end_sample':   int(group_end),
            'start_time':   float(group_start / fs),
            'end_time':     float(group_end / fs),
            'duration_ms':  float((group_end - group_start) / fs * 1000),
        }
        if num_channels > 1:
            event['n_channels'] = len(overlapping_chs)
            event['channels']   = sorted(overlapping_chs)

        validated.append(event)

    print(f"Found {len(validated)} ripples")

    # Save
    print("Saving...")
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    np.save(save_path / 'lfp.npy', lfp)
    np.save(save_path / 'ripple_filtered.npy', ripple_filtered)
    np.save(save_path / 'fs.npy', np.array([fs]))
    with open(save_path / 'validated_ripples.json', 'w') as f:
        json.dump(validated, f, indent=2)
    print("Done!")
