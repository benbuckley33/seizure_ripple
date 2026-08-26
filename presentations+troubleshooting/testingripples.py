import sys
import os
from scipy import signal
import numpy as np
import psutil
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

filepath = '/media/ben_npx/real_11-1_recording7_g0/real_11-1_recording7_g0_imec0/real_11-1_recording7_g0_t0.imec0.ap.bin'
final_filepath = '/media/ben3X/apollo_chronic/rippleorno.bin'

file_size = os.path.getsize(filepath)
total_values = file_size // 2
rows = total_values // 385

# print(f'Total rows: {rows}')

# data = np.memmap(filepath, dtype='int16', mode='r', shape=(rows, 385))
# data = data[:, 0:384]

# output_memmap = np.memmap(final_filepath, dtype='float32', mode='w+', shape=(rows, 384))

# # Bandpass filter 100-250 Hz
# sos_bandpass = signal.butter(4, [100, 250], 'bandpass', fs=30000, output='sos')

# # Notch filters for 60 Hz harmonics
# notch_freqs = [60, 120, 180, 240, 300, 360, 420, 480]
# notch_filters = []
# for freq in notch_freqs:
#     b, a = signal.iirnotch(freq, Q=30, fs=30000)
#     sos_notch = signal.tf2sos(b, a)
#     notch_filters.append(sos_notch)

# print(f"Memory usage: {psutil.Process().memory_info().rss / 1024**3:.1f} GB")
# print(f'Processing all data...')

# # Apply bandpass and notch filters to each channel
# def filter_channel(channel_data):
#     # Apply bandpass filter
#     filtered = signal.sosfiltfilt(sos_bandpass, channel_data)
#     # Apply notch filters
#     for sos_notch in notch_filters:
#         filtered = signal.sosfiltfilt(sos_notch, filtered)
#     return filtered

# filtered_channels = Parallel(n_jobs=16)(
#     delayed(filter_channel)(data[:, i]) 
#     for i in range(384)
# )

# filtered_data = np.column_stack(filtered_channels)

# output_memmap[:] = filtered_data
# output_memmap.flush()

# del output_memmap

# print(f'File saved!')

# Visualization
filtered_data = np.memmap(final_filepath, dtype='float32', mode='r', shape=(rows, 384))

channel = 0
start_sample = 0
duration_seconds = 60
samples_to_plot = 30000 * duration_seconds

plt.figure(figsize=(15, 4))
plt.plot(filtered_data[start_sample:start_sample + samples_to_plot, channel])
plt.title(f'Channel {channel} - Bandpass filtered 100-250 Hz with notch filters')
plt.xlabel('Samples')
plt.ylabel('Amplitude')
plt.show()