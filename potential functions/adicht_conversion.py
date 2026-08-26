import numpy as np
import scipy
import sys
import os
sys.path.append(os.path.expanduser("~/Documents"))
from sleizure.functions.just_running_for_labeling import detect_swr


MAT_PATH  = '/media/ben3X/(C)LFP_Ripples/Raw/01_29_24/01_29_24.mat'
mat = scipy.io.loadmat(MAT_PATH, variable_names=['x14', 'x13'])
hpc = mat['x14'].squeeze()
cort = mat['x13'].squeeze()

#mat = scipy.io.loadmat('/media/ben3X/(C)LFP_Ripples/Raw/C017/20260606.mat', variable_names=['data', 'datastart', 'dataend'])
#datastart = mat['datastart'].flatten().astype(int) - 1
#dataend   = mat['dataend'].flatten().astype(int)
#hpc  = mat['data'][0, datastart[0]:dataend[0]]
#cort = mat['data'][0, datastart[1]:dataend[1]]
print(mat.keys())

hpc_ch  = hpc.astype(np.float32) * 1e6
cort_ch = cort.astype(np.float32) * 1e6

lfp = np.stack([hpc_ch, cort_ch], axis=1)  # shape: (samples, 2)
print(lfp.shape)

detect_swr(lfp = lfp, 
           cortical_channel = 1,
           hip_channels = 0,
           sw_channel = 0,
           save_path = '/media/ben3X/(C)LFP_Ripples/REAL_TESTING_SCOTT'
           )

