import os 
import numpy as np
from scipy.signal import sosfiltfilt, butter, iirnotch, resample
from scipy.stats import zscore
import sys
sys.path.append(os.path.expanduser("~/Documents"))
from ripseiz.functions.plotting_ripples import plot_ripples

def get_ripples(data, 
                      hip_ch,
                      base_save_path,
                      animal,
                      n_channels,
                      rip_stds = (5,4,3,2),
                      min_rip_dur = 15,
                      max_rip_dur = 200,
                      merge_time = 15,
                      min_channels = 10,
                      fs = 1000,
                      plot = False
                      ):

    print('=' * 100)
    print(f'Detecting ripples in {data}')
    valid_channel_counts = [384, 1536]
    if n_channels not in valid_channel_counts:
        raise ValueError(f'Unknown probe config for {n_channels} channels')
#=====================================================================================================
#Filtering functions
#=====================================================================================================
    def bandpass(lfp, lfreq, hfreq, filt_order):
            sos = butter(filt_order, [lfreq, hfreq], btype = 'bandpass', output = 'sos', fs = fs)
            return sosfiltfilt(sos, lfp, axis = 0)

    def envelope_amplitude(filt_lfp, bin_time):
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
        return zscore(smoothed_signal)
#=====================================================================================================
#Load in data
#=====================================================================================================
    file_size = os.path.getsize(data)
    print(file_size % (n_channels * 4))
    n_samples = file_size // (n_channels * 4)
    hip_channels = np.arange(hip_ch[0], hip_ch[1] + 1)
    merge_samples = fs * (merge_time / 1000)
    lfp = np.memmap(data, dtype = 'float32', mode = 'r', shape = (n_samples, n_channels))
    rip_band = bandpass(lfp[:, hip_channels], 100, 250, 4)
    rip_env = envelope_amplitude(rip_band, .025) 

    print(f'STD: {np.std(lfp[:, hip_channels])}')
#=====================================================================================================
#Identify candidate events in each channel
#=====================================================================================================
   
    for rip_std in rip_stds:
        ch_ripples  = []
        active_ch = []
        ripples = []
        for pos, val in enumerate(hip_channels):
                rip_bool = rip_env[:,pos] > rip_std
                rip_int = rip_bool.astype(int)
                rip_int = np.concatenate([[0], rip_int, [0]])
                rip_diff = np.diff(rip_int)
                rip_start = np.where(rip_diff == 1)[0]
                rip_end = np.where(rip_diff == -1)[0]
                rip_cand = []
                rip_samples = fs * (min_rip_dur / 1000)
                for i in range(len(rip_start)):
                    if (rip_end[i] - rip_start[i]) < rip_samples:
                        continue
                    rip_cand.append([rip_start[i], rip_end[i]])
                print(f'Channel {val} has {len(rip_cand)} ripples')
    #=====================================================================================================
    #Merge events less than 15 ms apart
    #=====================================================================================================
                if len(rip_cand) == 0:
                    continue
                merged_events = []
                used_events = []
                merged_events.append(rip_cand[0])
                for i in range(len(rip_cand) - 1):
                    if (rip_cand[i+1][0] - rip_cand[i][1]) < merge_samples:
                        merged_events[-1][1] = rip_cand[i+1][1]
                        used_events.append(rip_cand[i+1])
                    elif not rip_cand[i] in used_events:
                        merged_events.append(rip_cand[i])
                        used_events.append(rip_cand[i])
                if not rip_cand[-1] in used_events:
                    merged_events.append(rip_cand[-1])
                ch_ripples.append(merged_events)
                active_ch.append(val)
    #=====================================================================================================
    #Multi-channel validation
    #=====================================================================================================
        sorted_rips = []
        for i, val in enumerate(ch_ripples):
            for ev in val:
                sorted_rips.append([ev[0], ev[1], i])
        sorted_rips.sort(key=lambda hipp: hipp[0])
        used = []
        multi_channel_rej = 0

        for i in range(len(sorted_rips)):
            if i in used:
                continue
            channels = []
            overlapping_events = []
            for ev in range(len(sorted_rips)):
                if (sorted_rips[i][1] > sorted_rips[ev][0]
                        and sorted_rips[i][0] < sorted_rips[ev][1]
                        and not ev == i):
                    channels.append(sorted_rips[ev][2])
                    overlapping_events.append(ev)
            if len(channels) + 1 >= min_channels:
                ripples.append([int(sorted_rips[i][0]),
                                        int(sorted_rips[i][1]),
                                        [int(c) for c in channels]])
                used.append(i)
                used.extend(overlapping_events)
            else:
                multi_channel_rej += 1
    #=====================================================================================================
    #Discard events more than 200 ms long and save
    #=====================================================================================================
        max_dur_samples = fs * (max_rip_dur / 1000)
        rejected_long = [ev for ev in ripples if (ev[1] - ev[0]) > max_dur_samples]
        ripples = [ev for ev in ripples if (ev[1] - ev[0]) <= max_dur_samples]
        
        
        ripples = np.array(ripples, dtype = object)
        proc_save_dir = f'{base_save_path}/Processed/{animal}/sens_analysis'
        os.makedirs(proc_save_dir, exist_ok = True)
        proc_save_path = f'{proc_save_dir}/ripples{rip_std}.npy'
        np.save(proc_save_path, ripples, allow_pickle = True)
#=====================================================================================================
#Print statements and plot
#=====================================================================================================
        print(f'Not detected on enough channels: {multi_channel_rej}')
        print(f'Rejected for being too long: {len(rejected_long)}')
        print(f'{len(ripples)} ripples detected')
        print(f'Ripple times saved to: {proc_save_path}')


    fig_save_path = f'{base_save_path}/Figures/{animal}'


    active_positions = [i for i, val in enumerate(hip_channels) if val in active_ch]

    if plot:
        plot_ripples(lfp[:,hip_channels][:, active_positions],
                    rip_band[:, active_positions],
                    rip_env[:, active_positions],
                    ripples,
                    fig_save_path,
                    rip_std
                    )
