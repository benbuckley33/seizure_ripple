from scipy import signal
import numpy as np

def detect_seizures(lfp_data, fs,
                    pband=(4, 8),       # frequency band for power thresholding
                    ptCut=95,           # percentile threshold
                    pzit=2.0,           # merge gap in seconds
                    mszt=0.5,           # minimum seizure duration in seconds
                    tb=2.0,             # time buffer in seconds around each seizure
                    ttv=3.0):           # trough threshold multiplier (x std of signal)

    lfp_data = lfp_data.astype(np.float64)
    n_samples, n_channels = lfp_data.shape if lfp_data.ndim > 1 else (len(lfp_data), 1)
    if lfp_data.ndim == 1:
        lfp_data = lfp_data[:, np.newaxis]

    t_eeg = np.arange(n_samples) / fs  # time vector in seconds
    all_seizures = []

    for channel in range(n_channels):
        ch_data = lfp_data[:, channel]

        # --- Trough threshold (calculated from full signal std, matching MATLAB) ---
        trough_thresh = -np.std(ch_data) * ttv  # troughs must be more negative than this

        # --- Spectrogram ---
        win_len = int(1.0 * fs)         # 1 second window
        overlap = int(0.75 * win_len)   # 75% overlap
        step = win_len - overlap        # samples per spectrogram step

        f, t_spec, Sxx = signal.spectrogram(ch_data, fs=fs, nperseg=win_len,
                                             noverlap=overlap, scaling='density')

        # --- Band power ---
        band_mask = (f >= pband[0]) & (f <= pband[1])
        band_power = np.mean(Sxx[band_mask, :], axis=0)  # shape: (n_time_bins,)

        # --- Percentile threshold ---
        tVal = np.percentile(band_power, ptCut)
        above = (band_power > tVal).astype(int)

        # --- Find rising and falling edges ---
        diff_above = np.diff(above)
        riseI = np.where(diff_above > 0)[0] + 1
        fallI = np.where(diff_above < 0)[0] + 1

        if len(riseI) == 0 or len(fallI) == 0:
            print(f"Channel {channel}: no threshold crossings found")
            continue

        # --- Trim unmatched edges (matching MATLAB logic) ---
        if fallI[0] < riseI[0]:
            fallI = fallI[1:]
        if len(riseI) == 0 or len(fallI) == 0:
            continue
        if riseI[-1] > fallI[-1]:
            riseI = riseI[:-1]
        if len(riseI) == 0 or len(fallI) == 0:
            continue

        # --- Convert spectrogram bin indices to times, add buffer ---
        starts = t_spec[riseI] - tb
        ends = t_spec[fallI] + tb
        starts = np.clip(starts, 0, t_eeg[-1])
        ends = np.clip(ends, 0, t_eeg[-1])

        # --- Merge events closer than pzit seconds ---
        merged = []
        cur_start, cur_end = starts[0], ends[0]
        for s, e in zip(starts[1:], ends[1:]):
            if s - cur_end < pzit:
                cur_end = max(cur_end, e)
            else:
                merged.append((cur_start, cur_end))
                cur_start, cur_end = s, e
        merged.append((cur_start, cur_end))

        # --- Filter by minimum duration, then validate with trough detection ---
        for s, e in merged:
            duration = e - s
            if duration < mszt:
                continue

            # get EEG samples within this window
            start_idx = int(np.round(s * fs))
            end_idx = int(np.round(e * fs))
            start_idx = np.clip(start_idx, 0, n_samples - 1)
            end_idx = np.clip(end_idx, 0, n_samples - 1)

            segment = ch_data[start_idx:end_idx]

            # --- Trough detection (matching MATLAB findpeaks on inverted signal) ---
            # find negative peaks (troughs) in the segment
            peaks, _ = signal.find_peaks(-segment)  # invert to find troughs
            if len(peaks) == 0:
                continue
            trough_vals = segment[peaks]  # actual trough values (negative)

            # keep only troughs that cross the threshold
            valid_troughs = trough_vals[trough_vals < trough_thresh]

            # only keep seizure if it has valid troughs
            if len(valid_troughs) == 0:
                continue

            all_seizures.append({
                'start_time': s,
                'end_time': e,
                'start_idx': start_idx,
                'end_idx': end_idx,
                'channel': channel,
                'duration': duration,
                'n_troughs': len(valid_troughs)
            })

    print(f"Seizures detected: {len(all_seizures)}")
    for sz in all_seizures:
        print(f"  Channel {sz['channel']}: {sz['start_time']:.1f}s - {sz['end_time']:.1f}s "
              f"(duration: {sz['duration']:.1f}s, troughs: {sz['n_troughs']})")

    return all_seizures


lfp_data = np.fromfile(

    '/media/ben3X/(B)Medial_Septum/raw/ms7_gary/ms7_gary_g0_t0.obx0.obx.bin',

    dtype=np.int16  # or whatever your data type is

)

detect_seizures(lfp_data, fs=30000)

