import sys
import numpy as np
sys.path.append('/home/ben/Documents')
from sleizure.functions.find_seizures import find_seizures, curate_seizures, save_seizures
from scipy.signal import resample


path = '/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_t0.obx0.obx.bin'
save_path = '/media/ben3X/(E)HPC_Acute/Processed/E078/seizures.npy'
n_channels = 13     
eeg_channel = 2       
orig_fs = 30303   
fs = 1000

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

fs = 1000 
seizures, clean, power, thresh_val = find_seizures(eeg, fs)
labeled = curate_seizures(seizures, clean, fs)
save_seizures(labeled, fs, save_path)