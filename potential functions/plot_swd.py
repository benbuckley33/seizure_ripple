#Might be a good function for plotting seizures? Have to test out the uncommented code.

import numpy as np
from scipy import signal
from probeinterface import read_spikeglx
from probeinterface.plotting import plot_probe
import matplotlib.pyplot as plt

# ---- Read in probe ----
meta_filepath = '/media/ben2X/npx_data/aaron_judge_99/real_11-1_recording3_g0/real_11-1_recording3_g0_imec0/real_11-1_recording3_g0_t0.imec0.ap.meta'
probe = read_spikeglx(meta_filepath)

fig, ax = plt.subplots()
help(plot_probe)
plot_probe(probe, ax = ax, with_contact_id = False, with_device_index = True)
ax.set_title('Selected Electrodes')
plt.tight_layout()
plt.savefig('/home/ben/probe_layout.png', dpi=300, bbox_inches='tight')
print("Figure saved to /home/ben/probe_layout.png")
plt.show()
print(f"Min y-coordinate: {probe.contact_positions[:, 1].min()} µm")
print(f"Max y-coordinate: {probe.contact_positions[:, 1].max()} µm")
print(f"Channel at min y: {probe.device_channel_indices[np.argmin(probe.contact_positions[:, 1])]}")
print(f"Channel at max y: {probe.device_channel_indices[np.argmax(probe.contact_positions[:, 1])]}")

# # ---- Read meta file ----
# def read_meta_file(meta_path):
#     with open(meta_path, 'r') as f:
#         lines = f.readlines()
#     meta_dict = {}
    
#     for line in lines:
#         parts = line.split('=')
#         if len(parts) == 2:
#             key = parts[0]
#             value = parts[1].strip()
#             meta_dict[key] = value
    
#     meta_dict['nSavedChans'] = int(meta_dict['nSavedChans'])
#     meta_dict['imSampRate'] = float(meta_dict['imSampRate'])
    
#     print("nSavedChans:", meta_dict['nSavedChans'])
#     print("imSampRate:", meta_dict['imSampRate'])

#     return meta_dict    

# meta_dict = read_meta_file(meta_filepath)

# # ---- Find ripples function (if needed) ----
# def find_ripples(ripple_data):
#     analytic_signal = signal.hilbert(ripple_data, axis = 0)
#     envelope_data = np.abs(analytic_signal)
#     baseline = np.median(envelope_data, axis = 0)
#     std = np.std(envelope_data, axis = 0)
#     threshold = baseline + (3 * std)
#     above_threshold = envelope_data > threshold
#     frac_above = np.mean(above_threshold, axis = 0)
#     return frac_above, above_threshold

# # ---- Read binary file ----
# def read_bin_file(binary_path, n_channels):
#     data = np.memmap(binary_path, dtype = np.int16, mode = 'r')
#     data = data.reshape(-1, n_channels)
#     return data

# binary_path = '/media/ben2X/npx_data/aaron_judge_99/real_11-1_recording3_g0/' \
#               'real_11-1_recording3_g0_imec0/real_11-1_recording3_g0_t0.imec0.ap.bin'
# data = read_bin_file(binary_path, meta_dict['nSavedChans'])
# print(f'Data shape: {data.shape}')
# print("First sample, first 5 channels:", data[0, :5])

# # ---- Take 20 minutes ----
# nsamples_20mins = int(30000 * 60 * 20)
# data = np.array(data[:nsamples_20mins, :], dtype=np.float32)

# # ---- Low-pass filter ----
# print("low pass filter")
# low_pass_freq = 300
# down_sample_factor = 30
# b, a = signal.butter(4, low_pass_freq, fs = 30000)

# chunk_size = 30000 * 60 
# n_samples = data.shape[0]
# n_chunks = int(np.ceil(n_samples /chunk_size))
# lfp_data = np.zeros_like(data, dtype = np.float32)
# for i in range(n_chunks):
#     start_idx = i * chunk_size
#     end_idx = min((i +1) * chunk_size, n_samples)
#     print(f'Filtering chunk {i+1}/{n_chunks}')
#     chunk = data[start_idx:end_idx, :]
#     lfp_data[start_idx:end_idx, :] = signal.filtfilt(b,a, chunk, axis = 0)

# print(f'Lowpass done: {lfp_data.shape}')

# # ---- Downsample and CAR ----
# print("downsample/car filter")
# ds_lfp = lfp_data[::down_sample_factor,:]
# print(ds_lfp.shape)
# median_signal = np.median(ds_lfp, axis = 1)
# car_filtered_data = ds_lfp - median_signal.reshape(-1,1)
# fs = 30000 / down_sample_factor

# # ---- SWD candidate detection in chunks ----
# def candidate_swd_chunked(lfp_data, fs, freq_band=(3, 8), z_power_thresh=2, amp_thresh=50, chunk_samples=60000):
#     n_samples, n_channels = lfp_data.shape
#     n_chunks = int(np.ceil(n_samples / chunk_samples))
#     all_candidates = np.zeros_like(lfp_data, dtype=bool)

#     b, a = signal.butter(4, freq_band, btype='band', fs=fs)

#     for i in range(n_chunks):
#         start = i * chunk_samples
#         end = min((i + 1) * chunk_samples, n_samples)
#         print(f"SWD detection chunk {i+1}/{n_chunks} ({start}:{end})")
#         chunk = lfp_data[start:end, :].astype(np.float32)
#         band_lfp = signal.filtfilt(b, a, chunk, axis=0)
#         analytic_signal = signal.hilbert(band_lfp, axis=0)
#         inst_power = np.abs(analytic_signal)
#         z_power = (inst_power - np.median(inst_power, axis=0)) / np.std(inst_power, axis=0)
#         troughs = band_lfp < -amp_thresh
#         power_ok = z_power > z_power_thresh
#         all_candidates[start:end, :] = troughs & power_ok

#     return all_candidates

# candidates = candidate_swd_chunked(car_filtered_data, fs=1000)
# print("Candidate events shape:", candidates.shape)

# # ---- Optional: save candidate events ----
# save_path = '/media/ben2X/processed_swd_candidates.npz'
# np.savez_compressed(save_path,
#                     candidates=candidates,
#                     sampling_rate= 1000)
# print(f"SWD candidates saved to {save_path}")

# # ---- Plot SWD events ----
# def plot_swd_events(lfp_data, candidates, fs, channel=0, pre_sec=10, post_sec=10, max_events=10):
#     """
#     Plot LFP around contiguous SWD events.
#     - lfp_data: downsampled & CAR filtered LFP (time x channels)
#     - candidates: boolean array of same shape indicating SWD presence
#     - fs: sampling rate
#     - channel: channel to plot
#     - pre_sec, post_sec: seconds before and after event to show
#     - max_events: maximum number of SWDs to plot
#     """
#     # find contiguous SWD events
#     swd_mask = candidates[:, channel]
#     diff = np.diff(np.concatenate(([0], swd_mask.astype(int), [0])))
#     start_idx = np.where(diff == 1)[0]
#     end_idx = np.where(diff == -1)[0]
    
#     n_events = min(len(start_idx), max_events)
#     print(f"Found {len(start_idx)} SWD events on channel {channel}, plotting {n_events}")
    
#     for i in range(n_events):
#         start = max(0, start_idx[i] - pre_sec*fs)
#         end = min(lfp_data.shape[0], end_idx[i] + post_sec*fs)
#         time = np.arange(start, end) / fs
        
#         plt.figure(figsize=(12,4))
#         plt.plot(time, lfp_data[start:end, channel])
#         plt.axvspan(start_idx[i]/fs, end_idx[i]/fs, color='red', alpha=0.3, label='SWD event')
#         plt.xlabel('Time (s)')
#         plt.ylabel('LFP (µV)')
#         plt.title(f'Channel {channel} - SWD Event {i+1}')
#         plt.legend()
#         plt.show()

# # Example usage: plot first 10 events on channel 0
# plot_swd_events(car_filtered_data, candidates, fs=1000, channel=0, pre_sec=10, post_sec=10, max_events=10)