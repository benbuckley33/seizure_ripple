import numpy as np
from scipy.signal import resample
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.get_csd import get_csd
import matplotlib.pyplot as plt
import json
import itertools

animal_ids = ['E023']
orig_fs = 30303
fs = 1000
n_channels = 13
path = '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.bin'
file = '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'
chan_file = '/media/ben3X/(E)HPC_Acute/Processed/E023/brain_alignment/channel_locations.json'
eeg_channel = 2
extra_pad = 1
#=============================================================================================
#load in seizure times + lfp
#=============================================================================================
for animal in animal_ids:
    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True).item()
    mask1 = np.isin(seizure_file['class'], [1])
    class1_seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))

def load_eeg(bin_path, n_channels, eeg_channel):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    target_samples = int(round(len(eeg) / (orig_fs / fs)))
    ds_eeg = resample(eeg, target_samples)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds_eeg

eeg = load_eeg(path, n_channels, eeg_channel)
#=============================================================================================
#Plot cortical seizure
#=============================================================================================
center_manual = 6477.25
half_duration_manual = 0.5
manual_time = None
#(center_manual - half_duration_manual, center_manual + half_duration_manual)
if manual_time is not None:
    seizures_to_plot = [manual_time]
else:
    seizures_to_plot = class1_seizures

seizure_count = 0
for start, end in seizures_to_plot:
    start_idx = int(start *fs)
    end_idx = int(end * fs)
    seizure = eeg[start_idx - (extra_pad * fs):end_idx + (extra_pad * fs)]
    half_duration = (end - start) / 2
    center = start + half_duration 
    csd_sub, channels, avg_lfp, plot_pad = get_csd(file,
              time = center,
              padding = half_duration + extra_pad,
              channels = [40,200],
              bad_channels = []
              )
    limit = np.nanpercentile(np.abs(csd_sub), 99)
    time_axis = (np.arange(avg_lfp.shape[0]) - plot_pad) / fs
seizure_count = 0
for start, end in seizures_to_plot:
    start_idx = int(start *fs)
    end_idx = int(end * fs)
    seizure = eeg[start_idx - (extra_pad * fs):end_idx + (extra_pad * fs)]
    half_duration = (end - start) / 2
    center = start + half_duration 
    csd_sub, channels, avg_lfp, plot_pad = get_csd(file,
              time = center,
              padding = half_duration + extra_pad,
              channels = [40,200],
              bad_channels = []
              )
    limit = np.nanpercentile(np.abs(csd_sub), 99)
    time_axis = (np.arange(avg_lfp.shape[0]) - plot_pad) / fs
    fig = plt.figure(constrained_layout = True, figsize = (16,7))
    gs = fig.add_gridspec(2,3, width_ratios = [2,10,0.5])
    ax_eeg = fig.add_subplot(gs[0, 1])
    ax_eeg.set_title('Cortical EEG')
    ax_csd = fig.add_subplot(gs[1, 1])
    ax_csd.set_title('Current Source Density')
    ax_sidebar = fig.add_subplot(gs[1,0], sharey = ax_csd)
    ax_color = fig.add_subplot(gs[1,2])
    
    im = ax_csd.imshow(
        csd_sub.T, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto',
        extent=[time_axis[0], time_axis[-1], channels[1], channels[0]] 
    )
    overlay_ch_real = np.arange(channels[0], channels[1], 10)  
    for ch_real in overlay_ch_real:
        ch_combined = ch_real // 2
        lfp = avg_lfp[:, ch_combined]
        scale = 4.0 / np.nanstd(lfp)
        scaled_lfp = ch_real + (lfp * scale)
        ax_csd.plot(time_axis, scaled_lfp, color='k', linewidth=0.7)

#=============================================================================================
#Build y-axis label
#=============================================================================================
    channel_location = []
    cont_chans = []
    with open(chan_file, 'r') as f:
        chan_loc = json.load(f)
    for v in range(channels[0], channels[1]):
        channel_location.append(chan_loc[f'channel_{v}']['brain_region'])
    for region, group in itertools.groupby(enumerate(channel_location), key = lambda pair:pair[1]):
        group = list(group)
        start_idx, end_idx = group[0][0], group[-1][0]
        cont_chans.append((region, start_idx +channels[0], end_idx+channels[0]))
   
    unique_regions = sorted(set(region for region, _, _ in cont_chans))
    cmap = plt.colormaps['tab20']
    region_colors = {}
    for i, region in enumerate(unique_regions):
        region_colors[region] = cmap(i / len(unique_regions))

    for region, y_start, y_end in cont_chans:
        y_center = (y_end + y_start) / 2
        ax_sidebar.axhspan(y_start,y_end, alpha = 0.4, color = region_colors[region])
        if (y_end - y_start) >= 5:
            ax_sidebar.text(0.5, y_center, region, ha = 'center', va = 'center')
        ax_sidebar.set_xlim(0,1)
        ax_sidebar.set_xticks([])
        ax_sidebar.set_yticks([])


    ax_csd.set_yticks(overlay_ch_real)
    ax_csd.set_yticklabels(overlay_ch_real)
    ax_csd.axvline(0 - (center - start), color='k', linestyle='--', alpha=0.6)
    ax_csd.axvline(0 + (end - center), color = 'k', linestyle = '--', alpha=0.6)
    ax_csd.set_xlabel('Time (s)')
    ax_csd.set_ylabel('Location')
    fig.colorbar(im, cax=ax_color, label='CSD')
    ax_csd.set_title(f'CSD (Time = {center})')
    ax_csd.invert_yaxis()

    fig = plt.figure(constrained_layout = True, figsize = (16,7))
    gs = fig.add_gridspec(2,3, width_ratios = [2,10,0.5])
    ax_eeg = fig.add_subplot(gs[0, 1])
    ax_eeg.set_title('Cortical EEG')
    ax_csd = fig.add_subplot(gs[1, 1])
    ax_csd.set_title('Current Source Density')
    ax_sidebar = fig.add_subplot(gs[1,0], sharey = ax_csd)
    ax_color = fig.add_subplot(gs[1,2])
    
    im = ax_csd.imshow(
        csd_sub.T, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto',
        extent=[time_axis[0], time_axis[-1], channels[1], channels[0]] 
    )
    overlay_ch_real = np.arange(channels[0], channels[1], 10)  
    for ch_real in overlay_ch_real:
        ch_combined = ch_real // 2
        lfp = avg_lfp[:, ch_combined]
        scale = 4.0 / np.nanstd(lfp)
        scaled_lfp = ch_real + (lfp * scale)
        ax_csd.plot(time_axis, scaled_lfp, color='k', linewidth=0.7)

#=============================================================================================
#Build y-axis label
#=============================================================================================
    channel_location = []
    cont_chans = []
    with open(chan_file, 'r') as f:
        chan_loc = json.load(f)
    for v in range(channels[0], channels[1]):
        channel_location.append(chan_loc[f'channel_{v}']['brain_region'])
    for region, group in itertools.groupby(enumerate(channel_location), key = lambda pair:pair[1]):
        group = list(group)
        start_idx, end_idx = group[0][0], group[-1][0]
        cont_chans.append((region, start_idx +channels[0], end_idx+channels[0]))
   
    unique_regions = sorted(set(region for region, _, _ in cont_chans))
    cmap = plt.colormaps['tab20']
    region_colors = {}
    for i, region in enumerate(unique_regions):
        region_colors[region] = cmap(i / len(unique_regions))

    for region, y_start, y_end in cont_chans:
        y_center = (y_end + y_start) / 2
        ax_sidebar.axhspan(y_start,y_end, alpha = 0.4, color = region_colors[region])
        if (y_end - y_start) >= 5:
            ax_sidebar.text(0.5, y_center, region, ha = 'center', va = 'center')
        ax_sidebar.set_xlim(0,1)
        ax_sidebar.set_xticks([])
        ax_sidebar.set_yticks([])


    ax_csd.set_yticks(overlay_ch_real)
    ax_csd.set_yticklabels(overlay_ch_real)
    ax_csd.axvline(0 - (center - start), color='k', linestyle='--', alpha=0.6)
    ax_csd.axvline(0 + (end - center), color = 'k', linestyle = '--', alpha=0.6)
    ax_csd.set_xlabel('Time (s)')
    ax_csd.set_ylabel('Location')
    fig.colorbar(im, cax=ax_color, label='CSD')
    ax_csd.set_title(f'CSD (Time = {center})')
    ax_csd.invert_yaxis()

#=============================================================================================
#Plot EEG
#=============================================================================================
    eeg_time = np.linspace(-half_duration - extra_pad, half_duration + extra_pad, len(seizure))
    ax_eeg.plot(eeg_time, seizure, color = 'k', linewidth = 0.8)
    ax_eeg.set_xlim(eeg_time[0], eeg_time[-1])
    plt.show()
    fig.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/E023/example_seizure.svg')
    # seizure_count += 1


#=============================================================================================
#RMS
# #=============================================================================================

# file_size = os.path.getsize(file)
#     rows = (file_size // 2) // total_channels
#     data = np.memmap(file, dtype='int16', mode='r', shape=(rows, total_channels))
#     sample = int(time * fs)
#     filt_pad = int((2 + padding) * fs)
#     filt_start = sample - filt_pad
#     filt_end = sample + filt_pad
#     filt_window = data[filt_start:filt_end, 0:(total_channels - 1)].astype(np.float64)
#     sos = signal.butter(4, [0.5, 500], btype='bandpass', fs=fs, output='sos')
#     filtered = signal.sosfiltfilt(sos, filt_window, axis=0)




