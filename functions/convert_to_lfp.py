import sys
import os
sys.path.append('/home/ben/Documents/sleizure')
from scipy import signal
import numpy as np
from functions.read_bin_file import read_bin_file

bin_path = '/media/ben2X/npx_data/aaron_judge_99/real_11-1_g0/real_11-1_g0_imec0/real_11-1_g0_t0.imec0.ap.bin'
data = read_bin_file(bin_path, 385)
data_check = np.memmap(bin_path)
print(data.shape)
print(data.dtype)


def convert_to_lfp(filepath, final_filepath, freq = 300, downsample_factor = 30, chunk_size = 30000000, pad_length = 3000):
    file_size = os.path.getsize(filepath)
    total_values = file_size // 2
    rows = total_values // 385
    data = np.memmap(filepath, dtype = 'int16', mode = 'r', shape = (rows, 385))
    data = data[:,0:384]
    chunks = []
    for start_idx in range(0, data.shape[0], chunk_size):
        end_idx = start_idx + chunk_size
        pad_start = max(0, start_idx - pad_length)
        pad_end = min(data.shape[0], end_idx + pad_length)
        padded_chunk = data[pad_start:pad_end, :]
        sos = signal.butter(4, freq, 'lowpass', fs = 30000, output = 'sos')
        lfp_padded = signal.sosfiltfilt(sos, padded_chunk, axis = 0)
        lfp_chunk = lfp_padded[start_idx - pad_start: end_idx - pad_start, :]
        downsampled_lfp = lfp_chunk[::downsample_factor, :]
        chunks.append(downsampled_lfp)
    lfp_ds = np.vstack(chunks)
    np.save(final_filepath, lfp_ds)
    return lfp_ds




