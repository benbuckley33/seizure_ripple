import sys
import os
sys.path.append('/home/ben/Documents/sleizure')
from scipy import signal
import numpy as np
from functions.read_bin_file import read_bin_file
import psutil
from joblib import Parallel, delayed
from functions.filter_parallelization import filter_parallelization
def convert_to_lfp(filepath, final_filepath, freq = 300, downsample_factor = 30, chunk_size = 1000000, pad_length = 3000, apply_notch = False):
    file_size = os.path.getsize(filepath)
    total_values = file_size // 2
    rows = total_values // 385

    downsampled_rows = 0
    for start_idx in range(0, rows, chunk_size):
        end_idx = min(start_idx + chunk_size, rows)
        chunk_rows = end_idx - start_idx
        downsampled_rows += (chunk_rows + downsample_factor - 1) // downsample_factor

    chunks = (rows + chunk_size - 1) // chunk_size
    print(f'Exact downsampled rows: {downsampled_rows}')
    print(f'Total rows: {rows}')
    print(f'Chunk size: {chunk_size}')
    print(f'Number of chunks: {chunks}')
    data = np.memmap(filepath, dtype = 'int16', mode = 'r', shape = (rows, 385))
    data = data[:,0:384]
    output_memmap = np.memmap(final_filepath, dtype = 'float32', mode = 'w+', shape = (downsampled_rows, 384))
    sos = signal.butter(4, freq, 'lowpass', fs = 30000, output = 'sos')
    write_ptr = 0
    for i, start_idx in enumerate(range(0, data.shape[0], chunk_size)):
        print(f"Memory usage: {psutil.Process().memory_info().rss / 1024**3:.1f} GB")
        print(f'Processing chunk {i+1}, start_idx = {start_idx}')
        end_idx = min(start_idx + chunk_size, data.shape[0])
        pad_start = max(0, start_idx - pad_length)
        pad_end = min(data.shape[0], end_idx + pad_length)
        padded_chunk = data[pad_start:pad_end, :]
        notch_freqs = [60, 120, 180, 240, 300, 360, 420, 480]
        filtered_channels = Parallel(n_jobs = 16)(delayed(filter_parallelization)(padded_chunk[:, i], sos, apply_notch, notch_freqs) for i in range(384))
        lfp_padded = np.column_stack(filtered_channels)
        lfp_chunk = lfp_padded[start_idx - pad_start: end_idx - pad_start, :]
        print(f'LFP Chunk: {lfp_chunk[:40,1]}')
        downsampled_lfp = lfp_chunk[::downsample_factor, :]
        print(f'Downsampled LFP: {downsampled_lfp[:40,1]}')
        n_down = downsampled_lfp.shape[0]
        output_memmap[write_ptr:write_ptr + n_down] = downsampled_lfp
        write_ptr += n_down
    output_memmap.flush()
    del output_memmap
    final_memmap = np.memmap(final_filepath, dtype = 'float32', mode = 'r+', shape = (write_ptr, 384))
    del final_memmap
    print(f'File saved!')




