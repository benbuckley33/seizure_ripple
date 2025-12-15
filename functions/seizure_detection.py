from scipy import signal
import numpy as np

def detect_seizures(lfp_data):
    candidate_seizures = []
    sos = signal.butter(4, [3,7], 'bandpass', fs = 1000, output = 'sos')
    bandpass = signal.sosfiltfilt(sos, lfp_data, axis = 0)
    hilb = signal.hilbert(bandpass, axis = 0)
    power = np.abs(hilb)
    std = np.std(power, axis = 0)
    mean_power = np.mean(power, axis = 0)
    threshold = mean_power + 2.5 * std
    bool_power = power > threshold
    for channel in range(384):
        channel_data = bool_power[:, channel]
        np_bool = channel_data.astype(int)
        np_diff = np.diff(np_bool)
        start = np.where(np_diff == 1)[0]
        end = np.where(np_diff == -1)[0]
        for i in range(min(len(start), len(end))):
            duration = end[i] - start[i]
            if duration >= 600:
                candidate_seizures.append({
                    'start_time': start[i],
                    'end_time': end[i],
                    'channel': channel,
                    'duration': duration  
                })
    print(candidate_seizures[:5])
    print(len(candidate_seizures))
    return candidate_seizures





