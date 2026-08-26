import numpy as np
from scipy import signal
from scipy.signal import sosfiltfilt, butter, iirnotch, resample
from scipy.stats import zscore
import json
from sleizure.functions.plotting_ripples import plot_ripples
import os

def detect_swr(lfp, 
            cortical_channel, 
            hip_channels, 
            sw_channel, 
            save_path, 
            min_channels = 1, 
            fs = 2000,
            plot = True, 
            notch_filter = False,
            t_sharpwave = -2, #sharp wave deflection threshold (Z-score)
            t_cnoise = 2, #cortical noise threshold (Z-score)
            t_ripple_min = 2, #minimum threshold ripple band must stay above (Z-score)
            t_ripple_max = 3 ,#peak threshold the ripple band must hit once during an event (Z-score)
            sw_ripple_dur = 40, #time in ms in which a ripple most co-occur with a detected sharp wave (applied on both sides of sharp wave)
            rip_dur = 15,    #time in ms for minimum duration of a ripple
            merge_time = 15, #time in ms for threshold to merge detected events together
            smooth_cort = .008, #bin time in s for smoothing corticial signal
            smooth_rip = .025, #bin time in s for smoothing ripple signal
            lfreq_rip = 100, #lower frequency for ripple band
            hfreq_rip = 250, #higher frequency for ripple band
            lfreq_sw = 4, #lower frequency for sharp wave band
            hfreq_sw = 40, #higher frequency for sharp wave band
            lfreq_cnoise = 100, #lower frequency for cortical noise
            hfreq_cnoise = 499, #higher frequency for cortical noise
            filter_order = 4, #filter order for bandpassing
            q_notch = 30, #quality factor for notch filtering
            fs_target = 1000, #target sample frequency (Hz)
            cnoise_per_t = .4, #percent that cortical noise has to exceed during a candidate ripple to be rejected
            cnoise_window = 250, 
            rip_max_dur = 200,
            **kwargs      
):
    
    if isinstance(hip_channels, int):
        hip_channels = [hip_channels]
    os.makedirs(save_path, exist_ok = True)

    #============================================================================================
    # HELPER FUNCTIONS
    #============================================================================================
    def bandpass(lfp, lfreq, hfreq, filt_order):
        sos = butter(filt_order, [lfreq, hfreq], btype = 'bandpass', output = 'sos', fs = fs)
        return sosfiltfilt(sos, lfp, axis = 0)
    def notch_filt(lfp, Q, fs):
        freq = [60, 120, 180, 240, 300]
        return iirnotch(freq, Q, fs)
    def envelope_amplitude(filt_lfp, bin_time):
        z_score = (filt_lfp - np.mean(filt_lfp)) / np.std(filt_lfp)
        noise_mask = np.zeros(len(z_score), dtype = bool)
        window = 125
        for i, val in enumerate(z_score):
            if val > 25:
                start_noise = max(0,i - window)
                end_noise = min(i + window, len(z_score))
                noise_mask[start_noise:end_noise] = True
        valid_mask = ~noise_mask
    
        abs_trace = np.abs(filt_lfp)
        win_samples = int(round(fs * bin_time))
        kernel = np.ones(win_samples) / win_samples
        if filt_lfp.ndim == 1:
            smoothed_signal = np.convolve(abs_trace, kernel, mode = 'same')

        else:
            smoothed_signal = []
            for ch in range(filt_lfp.shape[1]):
                smoothed_signal.append(np.convolve(abs_trace[:,ch], kernel, mode = 'same'))
            smoothed_signal = np.array(smoothed_signal).T
        mean = np.mean(smoothed_signal[valid_mask])
        std = np.std(smoothed_signal[valid_mask]) + 1e-8
        return (smoothed_signal - mean) / std
    #============================================================================================
    #1. Downsample to 1 KHz
    #============================================================================================
    target_samples = int(round(lfp.shape[0] / (fs / fs_target)))
    ds_lfp = resample(lfp, target_samples, axis = 0)
    fs = fs_target
    print('Downsampling done!')
    #============================================================================================
    #2. 60 Hz filtering
    #============================================================================================
    if notch_filter:
        notch_filt(ds_lfp, q_notch, fs)
        print('Notch filtering done!')
    #============================================================================================
    #3. Cortical noise rejection
    #============================================================================================ 
    print('trying!')
    cnoise_band = bandpass(ds_lfp[:,cortical_channel], lfreq_cnoise, hfreq_cnoise, filter_order)
    cnoise_env = envelope_amplitude(cnoise_band, smooth_cort)
    cnoise_bool_mask = cnoise_env > t_cnoise
    print('Cortical noise calculation done!')
    #============================================================================================
    #4. Sharp wave detection
    #============================================================================================
    sw_band = bandpass(ds_lfp[:, sw_channel], lfreq_sw, hfreq_sw, filter_order)
    sw_zscore = zscore(sw_band)
    sw_candidate = np.where(sw_zscore < t_sharpwave)[0]     
    minima = signal.argrelmin(sw_zscore, axis = 0, order = 5)[0]
    sw_match = np.intersect1d(sw_candidate, minima)
    sw_dur_samples = int(round(fs * (sw_ripple_dur / 1000)))
    sw_start = sw_match - sw_dur_samples
    sw_end = sw_match + sw_dur_samples
    sw_bool_mask = np.zeros(len(sw_zscore), dtype = bool)
    for i in range(len(sw_start)):
        if sw_start[i] >= 0 and sw_end[i] <= len(sw_zscore):
            sw_bool_mask[sw_start[i]:sw_end[i]] = True  
    print(f'Sharp wave detected: {sum(sw_bool_mask)}')
    #============================================================================================
    #5. Ripple detection
    #============================================================================================
    ripple_band = bandpass(ds_lfp[:, hip_channels], lfreq_rip, hfreq_rip, filter_order)        
    rip_env = envelope_amplitude(ripple_band, smooth_rip)
    hipp_ripps = []
    for e in range(len(hip_channels)):
        print(f'entering loop')
        rip_bool = rip_env[:,e] > t_ripple_min 
        rip_int = rip_bool.astype(int)
        rip_int = np.concatenate([[0], rip_int, [0]])
        rip_diff = np.diff(rip_int)
        rip_start = np.where(rip_diff == 1)[0]
        rip_end = np.where(rip_diff == -1)[0]
        rip_event = []
        rip_samples = fs * (rip_dur / 1000)
        sw_rej = 0
        cnoise_rej = 0
        for i in range(len(rip_start)):
            if (rip_end[i] - rip_start[i]) < rip_samples:
                continue 
            if not np.any(rip_env[rip_start[i]:rip_end[i], e] > t_ripple_max):  
                continue
            if not np.any(sw_bool_mask[rip_start[i]:rip_end[i]]):
                sw_rej += 1                              
                continue
            window_start = max(0, rip_start[i] - cnoise_window)
            window_end = min(len(cnoise_bool_mask), rip_end[i] + cnoise_window)
            cnoise_per = np.sum(cnoise_bool_mask[window_start:window_end]) / len(cnoise_bool_mask[window_start:window_end])
            if cnoise_per >= cnoise_per_t:
                cnoise_rej += 1
                continue
            rip_event.append([rip_start[i],rip_end[i]])
        if len(rip_event) == 0:
            continue
        else:
            merge_samples = fs * (merge_time / 1000)
            merged_events = []
            used_events = []
            merged_events.append(rip_event[0])
            for i in range(len(rip_event) - 1):
                if (rip_event[i+1][0] - rip_event[i][1]) < merge_samples:           
                    merged_events[-1][1] = rip_event[i+1][1]
                    used_events.append(rip_event[i+1])
                elif not rip_event[i] in used_events: 
                    merged_events.append(rip_event[i])
                    used_events.append(rip_event[i])
            if not rip_event[-1] in used_events:
                merged_events.append(rip_event[-1])
            filtered_events = []
            for i in merged_events:
                if i[1] - i[0] >= rip_max_dur:
                    continue
                filtered_events.append(i)
            if filtered_events:
                hipp_ripps.append(filtered_events)
            print(f'size of rip events: {len(rip_event)}')
            print(f'Sharp wave rejections: {sw_rej}')
            print(f'Cortical noise rejections: {cnoise_rej}')
    #============================================================================================
    #6. Multi-channel validation (if necessary)
    #============================================================================================
    hipp_ripps_flattened = []
    for i, val in enumerate(hipp_ripps):
        for e in val:
            hipp_ripps_flattened.append([e[0],e[1], i])
    
    grouped_events = []
    used = []
    hipp_ripps_flattened.sort(key = lambda hipp: hipp[0])
    multi_channel_rej= 0
    for i in range(len(hipp_ripps_flattened)):
        if i in used:
            continue
        channels = []
        overlapping_events = []
        for ev in range(len(hipp_ripps_flattened)):
            if hipp_ripps_flattened[i][1] > hipp_ripps_flattened[ev][0] and hipp_ripps_flattened[i][0] < hipp_ripps_flattened[ev][1] and not ev == i:
                channels.append(hipp_ripps_flattened[ev][2])
                overlapping_events.append(ev)
        if len(channels) + 1 >= min_channels:
            grouped_events.append([int(hipp_ripps_flattened[i][0]), int(hipp_ripps_flattened[i][1]), [int(c) for c in channels]])
            used.append(i)
            used.extend(overlapping_events)
        else:
            multi_channel_rej += 1
    print(f'Not detected on enough channels: {multi_channel_rej}')
    #============================================================================================
    #7. Save relevant files
    #============================================================================================
    print('Saving...')
    if grouped_events == []:
        print(f'No ripples detected!!!')
        return []
    else:
        detection_settings = {
        "sharpwave_zscore_threshold":       t_sharpwave, 
        "cortical_noise_zscore_threshold":  t_cnoise, 
        "ripple_zscore_edge":               t_ripple_min,
        "ripple_zscore_peak":               t_ripple_max,
        "sharpwave_min_dur_ms":             sw_ripple_dur, 
        "ripple_min_dur_ms":                rip_dur,    
        "ripple_merge_time_ms":             merge_time, 
        "cortical_smooth_window_secs":      smooth_cort, 
        "ripple_smooth_window_secs":        smooth_rip, 
        "ripple_band_low_filter":           lfreq_rip, 
        "ripple_band_high_filter":          hfreq_rip, 
        "sharpwave_band_low_filter":        lfreq_sw, 
        "sharpwave_band_high_filter":       hfreq_sw, 
        "cortical_noise_band_low_filter":   lfreq_cnoise, 
        "cortical_noise_band_high_filter":  hfreq_cnoise,
        "filter_order":                     filter_order, 
        "notch_filter_quality_factor":      q_notch,
        "sampling_rate_target":             fs_target,
        "cortical_noise_threshold_ratio":   cnoise_per_t,
        "notch_filter":                     notch_filter,
        "sdet":                             t_ripple_min,
        "sdP":                              t_ripple_max,
        "noiseT":                           t_cnoise
        }

        np.save(save_path + '/lfp.npy', ds_lfp)
        np.save(save_path + '/ripple_filtered.npy', ripple_band)
        np.save(save_path + '/ripple_envs_rms.npy', rip_env)
        np.save(save_path + '/cort_env.npy', cnoise_env)
        np.save(save_path + '/noise_mask.npy', cnoise_bool_mask)
        np.save(save_path + '/sw_mask.npy', sw_bool_mask)
        np.save(save_path + '/fs.npy', np.array([fs]))

        with open(save_path + '/validated_ripples.json', 'w') as file:
            validated = []
            for ev in grouped_events:
                validated.append({
                    'start_sample': ev[0],
                    'end_sample':   ev[1],
                    'channels':     ev[2],
                    'duration_ms':  (ev[1] - ev[0]) / fs * 1000
                })
            json.dump(validated, file)

        with open(save_path + '/detection_settings.json', 'w') as file:
            json.dump(detection_settings, file)

        print(f'{len(grouped_events)} ripples found!')
        multichannel = len(hip_channels) > 1
        if plot:
            plot_ripples(ds_lfp[:,hip_channels], 
                            ds_lfp[:,cortical_channel],
                            ripple_band,
                            rip_env,
                            cnoise_env,
                            grouped_events,
                            save_path,
                            t_ripple_min,
                            t_ripple_max,
                            cnoise_per_t,
                            ripple_window = 2000,
                            fs = 1000,
                            multi_channel = multichannel,
                            **kwargs)
        return grouped_events, ripple_band, rip_env, cnoise_env