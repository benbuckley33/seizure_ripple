import numpy as np
import scipy.io
import sys
import os

sys.path.append(os.path.expanduser("~/Documents"))
from sleizure.functions.swr_scott_testing import detect_swr_testing

MAT_PATH = '/media/ben3X/(C)LFP_Ripples/Raw/D010-C/0504_full24.mat'

mat = scipy.io.loadmat(MAT_PATH)
print(mat.keys())

# full combined signal
data = mat['data'].squeeze()

# channel boundaries from MATLAB metadata
starts = mat['datastart'].squeeze() - 1   # convert to python indexing
ends   = mat['dataend'].squeeze()

# extract channels
#channel 2 = HPC
hpc_ch = data[int(starts[1]):int(ends[1])].astype(np.float32) * 1e6

#channel 3 = cortical
cort_ch = data[int(starts[2]):int(ends[2])].astype(np.float32) * 1e6

# combine into (samples, channels)
lfp = np.stack([hpc_ch, cort_ch], axis=1)

print(lfp.shape)

detect_swr_testing(
    lfp=lfp,
    cortical_ch=1,
    num_channels=1,
    fs=2000,
    save_path='/media/ben3X/(C)LFP_Ripples/Processed/D010-C'
)

