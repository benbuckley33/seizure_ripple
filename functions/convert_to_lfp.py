import sys
import os
sys.path.append('/home/ben/Documents/sleizure')
from scipy import signal
import numpy as np
from functions.read_bin_file import read_bin_file
import psutil
from joblib import Parallel, delayed
from functions.filter_parallelization import filter_parallelization




def convert_to_lfp(filepath, final_filepath, n_channels, freq = 300, downsample_factor = 30, chunk_size = 1000000, pad_length = 3000, apply_notch = False, apply_car = False):
    probe_configs = {
    384: {'n_sync': 1, 'n_total': 385},
    1536: {'n_sync': 4, 'n_total': 1540},}
    
    if n_channels not in probe_configs:
        raise ValueError(F'Unknwo probe config for {n_channels} channels')
    n_sync = probe_configs[n_channels]['n_sync']
    n_total = probe_configs[n_channels]['n_total']

    file_size = os.path.getsize(filepath)
    total_values = file_size // 2
    rows = total_values // n_total

    downsampled_rows = 0
    for start_idx in range(0, rows, chunk_size):
        end_idx = min(start_idx + chunk_size, rows)
        chunk_rows = end_idx - start_idx
        downsampled_rows += (chunk_rows + downsample_factor - 1) // downsample_factor
    print(f'Total rows: {rows}')
    print(f'Exact downsampled rows: {downsampled_rows}')
    print(f'Chunk size: {chunk_size}')
    chunks = (rows + chunk_size - 1) // chunk_size
    print(f'Number of chunks: {chunks}')

    data = np.memmap(filepath, dtype = 'int16', mode = 'r', shape = (rows, n_total))
    data = data[:,0:n_channels]
    output_memmap = np.memmap(final_filepath, dtype = 'float32', mode = 'w+', shape = (downsampled_rows, n_channels))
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
        filtered_channels = Parallel(n_jobs = 16)(delayed(filter_parallelization)(padded_chunk[:, i], sos, apply_notch, notch_freqs) for i in range(n_channels))
        lfp_padded = np.column_stack(filtered_channels)
        lfp_chunk = lfp_padded[start_idx - pad_start: end_idx - pad_start, :]
        if apply_car:
            print('Applying CAR!')
            car_ref = np.median(lfp_chunk, axis=1, keepdims=True)
            lfp_chunk = lfp_chunk - car_ref
        print(f'LFP Chunk: {lfp_chunk[:40,1]}')
        downsampled_lfp = lfp_chunk[::downsample_factor, :]
        print(f'Downsampled LFP: {downsampled_lfp[:40,1]}')
        n_down = downsampled_lfp.shape[0]
        output_memmap[write_ptr:write_ptr + n_down] = downsampled_lfp
        write_ptr += n_down
    output_memmap.flush()
    del output_memmap
    final_memmap = np.memmap(final_filepath, dtype = 'float32', mode = 'r+', shape = (write_ptr, n_channels))
    del final_memmap
    print(f'File saved!')




