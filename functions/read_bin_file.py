import numpy as np

def read_bin_file(binary_path, n_channels):
    data = np.memmap(binary_path, dtype = np.int16, mode = 'r')
    data = data.reshape(-1, n_channels)
    return data