import numpy as np
from scipy import signal
from scipy.signal import resample, iirnotch, filtfilt
from scipy.stats import zscore
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def detect_swr_testing(
    lfp, cortical_ch, num_channels, fs, save_path,
    fs_target=1000, notch=False,
    sdet=1, sdP=2, SWT=-2,

    # ---- cortical noise params --------------------------------
    noiseT=1.5,
    noise_smooth_sec=0.010,
    noise_pct_thresh=0.20,
    noise_window_sec=0.100,
    noise_pad_sec=0.050,

    # ---- theta rejection params -------------------------------
    theta_ch=0,
    theta_std_thresh=2.0,
    # RMS window for theta envelope — long enough to smooth over
    # brief sharp-wave deflections in the 6-10Hz band
    theta_rms_sec=0.100,
    # Sliding window for pct-above calculation — long window means
    # a brief sharp wave (<100ms) can only contribute ~5-10%,
    # well below theta_pct_thresh
    theta_window_sec=1.000,
    # Fraction of theta_window_sec that must be above threshold.
    # 0.30 = sustained oscillation required, not a transient deflection
    theta_pct_thresh=0.30,
    # Pad theta mask on each side to cover full theta bursts
    theta_pad_sec=0.500,

    # ---- ripple detection params ------------------------------
    dur_thresh=0.015, merge_gap=0.015,
    rms_win_sec=0.002,
    smooth_win_sec=0.025,
    use_rms=True,
):

    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    np.save(save_path / 'lfp_raw.npy', lfp)

    # ============================================================
    # RESAMPLE
    # ============================================================

    print(f"Resampling {fs}Hz -> {fs_target}Hz...")

    target_samples = int(round(lfp.shape[0] * fs_target / fs))
    lfp = resample(lfp, target_samples, axis=0).astype(np.float32)
    fs  = fs_target

    print(f"LFP shape: {lfp.shape}")

    # ============================================================
    # NOTCH FILTER
    # ============================================================

    if notch:

        print("Notch filtering...")

        for freq in [60, 120, 180, 240, 300, 360, 420, 480]:

            if freq < fs / 2:

                b, a = iirnotch(freq, Q=30, fs=fs)
                lfp  = filtfilt(b, a, lfp, axis=0)

    # ============================================================
    # FILTER / ENVELOPE HELPERS
    # ============================================================

    def bandpass(data, low, high, fs, order=4):

        sos = signal.butter(
            order,
            [low / (fs / 2), high / (fs / 2)],
            btype='band', output='sos'
        )

        return signal.sosfiltfilt(sos, data, axis=0)

    def smooth_signal(data, fs, win_sec=0.008):

        win_samples = max(1, int(round(win_sec * fs)))
        kernel      = np.ones(win_samples) / win_samples

        if data.ndim == 1:
            return np.convolve(data, kernel, mode='same').astype(np.float32)

        out = np.empty_like(data)

        for col in range(data.shape[1]):
            out[:, col] = np.convolve(data[:, col], kernel, mode='same')

        return out

    def rms_envelope(data, fs, win_sec=0.002):
        """Short-window RMS: square -> moving average -> sqrt."""

        win_samples = max(1, int(round(win_sec * fs)))
        kernel      = np.ones(win_samples) / win_samples

        if data.ndim == 1:
            return np.sqrt(
                np.convolve(data.astype(np.float64) ** 2, kernel, mode='same')
            ).astype(np.float32)

        out = np.empty_like(data, dtype=np.float32)

        for col in range(data.shape[1]):
            out[:, col] = np.sqrt(
                np.convolve(
                    data[:, col].astype(np.float64) ** 2,
                    kernel, mode='same'
                )
            )

        return out

    def pct_in_window_mask(signal_1d, threshold, window_sec, pct_thresh, fs):
        """
        Returns a boolean mask that is True wherever the fraction of samples
        exceeding `threshold` within a sliding window of `window_sec` is
        >= pct_thresh.
        """

        above      = (signal_1d > threshold).astype(np.float32)
        win_samp   = max(1, int(round(window_sec * fs)))
        kernel     = np.ones(win_samp) / win_samp
        pct        = np.convolve(above, kernel, mode='same').astype(np.float32)

        return pct, pct >= pct_thresh

    def pad_mask(mask, pad_samples):
        """Expand a boolean mask by pad_samples on both sides."""

        if pad_samples <= 0:
            return mask

        kernel = np.ones(2 * pad_samples + 1)
        return np.convolve(mask.astype(np.float32), kernel, mode='same') > 0

    # ============================================================
    # CORTICAL NOISE MASK
    # ============================================================

    print("Building cortical noise mask...")

    cort_raw_filtered = bandpass(
        lfp[:, cortical_ch], 100, 499, fs
    ).astype(np.float32)

    cort_z   = zscore(cort_raw_filtered).astype(np.float32)
    cort_env = smooth_signal(np.abs(cort_z), fs, win_sec=noise_smooth_sec)

    pct_above, noise_mask_tight = pct_in_window_mask(
        cort_env, noiseT, noise_window_sec, noise_pct_thresh, fs
    )

    noise_mask = pad_mask(noise_mask_tight, int(round(noise_pad_sec * fs)))

    print(f"Noise coverage: {100 * noise_mask.mean():.1f}%")

    # ============================================================
    # THETA MASK  (pct-in-window, same logic as cortical noise)
    # ============================================================

    print("Building theta mask...")

    theta_filtered = bandpass(
        lfp[:, theta_ch], 6, 10, fs
    ).astype(np.float32)

    # Use a long RMS window (100ms) to smooth over brief SW deflections
    # in the theta band before z-scoring
    theta_env_rms = rms_envelope(theta_filtered, fs, win_sec=theta_rms_sec)
    theta_z       = zscore(theta_env_rms).astype(np.float32)

    # Long sliding window (1000ms): a 40-80ms sharp wave contributes
    # only 4-8% of the window, well below theta_pct_thresh=0.30
    theta_pct, theta_mask_tight = pct_in_window_mask(
        theta_z, theta_std_thresh, theta_window_sec, theta_pct_thresh, fs
    )

    theta_mask = pad_mask(theta_mask_tight, int(round(theta_pad_sec * fs)))

    print(f"Theta coverage: {100 * theta_mask.mean():.1f}%")

    # ============================================================
    # RIPPLE FILTER
    # ============================================================

    ripple_filtered = bandpass(
        lfp[:, :num_channels], 100, 250, fs
    ).astype(np.float32)

    # ============================================================
    # SHARP WAVE DETECTION
    # ============================================================

    print("Finding sharp wave troughs...")

    sw_filtered   = bandpass(lfp[:, :num_channels], 4, 40, fs).astype(np.float32)
    sw_zscore_arr = zscore(sw_filtered, axis=0).astype(np.float32)

    from scipy.signal import argrelmin

    sw_zscore_1d = sw_zscore_arr[:, 0]
    trough_cands = np.where(sw_zscore_1d < SWT)[0]
    local_minima = argrelmin(sw_zscore_1d, order=5)[0]
    trough_inds  = np.intersect1d(trough_cands, local_minima)

    swLag_samples = int(0.040 * fs)
    sw_mask       = np.zeros(len(sw_zscore_1d), dtype=bool)

    for t_idx in trough_inds:
        sw_mask[
            max(0, t_idx - swLag_samples):
            min(len(sw_mask), t_idx + swLag_samples)
        ] = True

    print(f"Found {len(trough_inds)} SW troughs")

    # ============================================================
    # RIPPLE ENVELOPES
    # ============================================================

    print("Computing ripple envelopes...")

    ripple_env_rms    = rms_envelope(ripple_filtered, fs, win_sec=rms_win_sec)
    ripple_env_smooth = smooth_signal(
        np.abs(ripple_filtered).astype(np.float32), fs, win_sec=smooth_win_sec
    )

    # ============================================================
    # RIPPLE DETECTION
    # ============================================================

    print("Detecting ripples...")

    min_samples   = int(dur_thresh * fs)
    merge_samples = int(merge_gap * fs)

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

    channel_events     = {}
    channel_env_rms    = {}
    channel_env_smooth = {}

    for ch in range(num_channels):

        valid = ~(noise_mask | theta_mask)

        def zscore_env(env_1d):

            if valid.sum() > 100:
                mu = env_1d[valid].mean()
                sd = env_1d[valid].std()
                if sd < 1e-10:
                    sd = 1.0
            else:
                mu, sd = 0.0, 1.0

            z = (env_1d - mu) / sd
            z[noise_mask | theta_mask] = 0.0

            return z

        rms_z    = zscore_env(ripple_env_rms[:, ch].copy())
        smooth_z = zscore_env(ripple_env_smooth[:, ch].copy())

        channel_env_rms[ch]    = rms_z
        channel_env_smooth[ch] = smooth_z

        detect_z = rms_z if use_rms else smooth_z

        above  = detect_z > sdet
        padded = np.concatenate([[0], above.astype(int), [0]])
        diff   = np.diff(padded)

        starts = np.where(diff == 1)[0]
        ends   = np.where(diff == -1)[0]

        raw_events = []

        for s, e in zip(starts, ends):

            if (e - s) < min_samples:
                continue

            if np.max(detect_z[s:e]) < sdP:
                continue

            if not np.any(sw_mask[s:e]):
                continue

            if np.any(theta_mask[s:e]):
                continue

            raw_events.append((s, e))

        channel_events[ch] = merge_events(raw_events, merge_samples)

        print(f"Ch {ch}: {len(channel_events[ch])} events")

    # ============================================================
    # CROSS CHANNEL VALIDATION
    # ============================================================

    all_events = [
        (s, e, ch)
        for ch, evs in channel_events.items()
        for s, e in evs
    ]

    all_events.sort(key=lambda x: x[0])

    validated = []
    used      = set()

    for i, (s, e, ch) in enumerate(all_events):

        if i in used:
            continue

        group_start = s
        group_end   = e
        overlapping = {ch}

        used.add(i)
        changed = True

        while changed:

            changed = False

            for j, (s2, e2, ch2) in enumerate(all_events):

                if j in used:
                    continue

                if s2 <= group_end and e2 >= group_start:

                    overlapping.add(ch2)
                    group_start = min(group_start, s2)
                    group_end   = max(group_end, e2)
                    used.add(j)
                    changed = True

        validated.append({
            "start_sample": int(group_start),
            "end_sample":   int(group_end),
            "start_time":   group_start / fs,
            "end_time":     group_end / fs,
            "duration_ms":  (group_end - group_start) / fs * 1000,
            "n_channels":   len(overlapping),
            "channels":     sorted(overlapping),
        })

    print(f"Total validated ripples: {len(validated)}")

    # ============================================================
    # SAVE
    # ============================================================

    np.save(save_path / 'lfp.npy',                lfp)
    np.save(save_path / 'ripple_filtered.npy',    ripple_filtered)
    np.save(save_path / 'fs.npy',                 np.array([fs]))
    np.save(save_path / 'cort_raw_filtered.npy',  cort_raw_filtered)
    np.save(save_path / 'cort_env.npy',           cort_env)
    np.save(save_path / 'noise_mask.npy',         noise_mask)
    np.save(save_path / 'cort_pct_above.npy',     pct_above.astype(np.float32))
    np.save(save_path / 'theta_env.npy',          theta_z.astype(np.float32))
    np.save(save_path / 'theta_pct.npy',          theta_pct.astype(np.float32))
    np.save(save_path / 'theta_mask.npy',         theta_mask)
    np.save(save_path / 'sw_mask.npy',            sw_mask)
    np.save(save_path / 'sw_zscore.npy',          sw_zscore_1d.astype(np.float32))

    ripple_envs_rms = np.column_stack([
        channel_env_rms[ch] for ch in range(num_channels)
    ])
    ripple_envs_smooth = np.column_stack([
        channel_env_smooth[ch] for ch in range(num_channels)
    ])

    np.save(save_path / 'ripple_envs_rms.npy',    ripple_envs_rms)
    np.save(save_path / 'ripple_envs_smooth.npy', ripple_envs_smooth)
    np.save(
        save_path / 'ripple_envs.npy',
        ripple_envs_rms if use_rms else ripple_envs_smooth
    )

    settings = {
        "sdet":              sdet,
        "sdP":               sdP,
        "noiseT":            noiseT,
        "noise_pct_thresh":  noise_pct_thresh,
        "noise_smooth_sec":  noise_smooth_sec,
        "noise_window_sec":  noise_window_sec,
        "noise_pad_sec":     noise_pad_sec,
        "SWT":               SWT,
        "theta_std_thresh":  theta_std_thresh,
        "theta_pct_thresh":  theta_pct_thresh,
        "theta_window_sec":  theta_window_sec,
        "theta_pad_sec":     theta_pad_sec,
        "use_rms":           use_rms,
        "rms_win_sec":       rms_win_sec,
        "smooth_win_sec":    smooth_win_sec,
    }

    with open(save_path / 'detection_settings.json', 'w') as f:
        json.dump(settings, f, indent=2)

    with open(save_path / 'validated_ripples.json', 'w') as f:
        json.dump(validated, f, indent=2)

    print("Done!")

    return validated