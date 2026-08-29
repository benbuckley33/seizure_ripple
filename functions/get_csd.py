import numpy as np
from scipy import signal
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d



def get_csd(file, time, padding, channels, bad_channels, fs, total_channels, chan_dist = 15):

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
    lfp = filtered[sample - plot_pad: sample + plot_pad, :]  
    avg_lfp = (lfp[:, 0::2] + lfp[:, 1::2]) / 2.0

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
#=============================================================================================
#Graphing
#=============================================================================================
    limit = np.nanpercentile(np.abs(csd_sub), 99)
    time_axis = (np.arange(avg_lfp.shape[0]) - plot_pad) / fs
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(
        csd_sub.T, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto',
        extent=[time_axis[0], time_axis[-1], channels[1], channels[0]] 
    )

    overlay_ch_real = np.arange(channels[0], channels[1], 10)  
    for ch_real in overlay_ch_real:
        ch_combined = ch_real // 2
        lfp = avg_lfp[:, ch_combined]
        scale = 4.0 / np.nanstd(lfp)
        scaled_lfp = ch_real + (lfp * scale)
        ax.plot(avg_lfp, scaled_lfp, color='k', linewidth=0.7)
        ax.text(avg_lfp[0] - 0.02, ch_real, f'{ch_real}', fontsize=7, va='center', ha='right')

    ax.axvline(0, color='k', linestyle='--', alpha=0.6)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Channel (real)')
    plt.colorbar(im, ax=ax, label='CSD')
    plt.title(f'CSD (Time = {time})')
    plt.tight_layout()
    plt.show()


    