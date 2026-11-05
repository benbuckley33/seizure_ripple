import numpy as np
from scipy import signal
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample

def get_csd(file, time, padding, channels, bad_channels, total_channels = 385, fs = 30000, chan_dist = 15, target_fs = 1000):
#=============================================================================================
#Load in file + filter
#=============================================================================================
    file_size = os.path.getsize(file)
    rows = (file_size // 2) // total_channels
    data = np.memmap(file, dtype='int16', mode='r', shape=(rows, total_channels))
    sample = int(time * fs)
    filt_pad = int((2 + padding) * fs)
    filt_start = sample - filt_pad
    filt_end = sample + filt_pad
    filt_window = data[filt_start:filt_end, 0:(total_channels - 1)].astype(np.float64)
    sos = signal.butter(4, [0.5, 500], btype='bandpass', fs=fs, output='sos')
    filtered = signal.sosfiltfilt(sos, filt_window, axis=0)
#=============================================================================================
#Average horizontal channels, take out bad channels, smooth and get CSD
#=============================================================================================
    plot_pad = int(padding * fs)
    center = filt_pad
    lfp = filtered[center - plot_pad: center + plot_pad, :]  
    target_samples = int(len(lfp) / (fs / target_fs))
    ds_lfp = resample(lfp, target_samples, axis = 0)
    plot_pad = int(padding * (target_fs))

    avg_lfp = (ds_lfp[:, 0::2] + ds_lfp[:, 1::2]) / 2.0

    bad_channels_combined = sorted(set(ch // 2 for ch in bad_channels))
    for ch in bad_channels_combined:
        if 0 < ch < avg_lfp.shape[1] - 1:
            avg_lfp[:, ch] = (avg_lfp[:, ch-1] + avg_lfp[:, ch+1]) / 2

    lfp_smooth = gaussian_filter1d(avg_lfp, sigma=3, axis=1)
    csd = np.full_like(lfp_smooth, np.nan)
    for i in range(1, lfp_smooth.shape[1] - 1):
        csd[:, i] = -(lfp_smooth[:, i-1] - 2*lfp_smooth[:, i] + lfp_smooth[:, i+1]) / chan_dist**2

    combined_start, combined_end = channels[0] // 2, channels[1] // 2
    csd_sub = csd[:, combined_start:combined_end]
    return csd_sub, channels, avg_lfp, plot_pad

#=============================================================================================
#RUN
# #=============================================================================================
# file = '/media/ben4X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'
# get_csd(file,
#         time = 4797.5,
#         padding = 0.5,
#         channels = [40,200],
#         bad_channels = []
#         )