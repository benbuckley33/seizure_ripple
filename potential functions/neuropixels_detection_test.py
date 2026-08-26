import os
import sys
import numpy as np
sys.path.append('/home/ben/Documents')
from sleizure.functions.swr_detection import detect_swr

file_size = os.path.getsize('/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy')
n_samples = file_size // (384 * 4)  # 4 bytes per float32
print(n_samples)


lfp = np.memmap('/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy', dtype = 'float32', mode = 'r', shape = (n_samples, 384))
print(lfp.shape, lfp.dtype)

detect_swr(lfp = lfp, 
           cortical_channel = 1,
           hip_channels = 310,
           sw_channel = 300,
           save_path = '/media/ben3X/(E)HPC_Acute/Figures/E023',
           min_channels = 1,
           fs = 1000,
           plot = True
           )
