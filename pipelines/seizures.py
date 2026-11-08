import sys
import numpy as np
sys.path.append('/home/ben/Documents')
from ripseiz.functions.find_seizures import find_seizures, curate_seizures, save_seizures
from ripseiz.functions.read_meta_file import read_meta_file
from ripseiz.functions.obx_to_probe_time import load_clock_map, obx_to_probe_time
from scipy.signal import resample


path = '/media/ben4X/(G)Cholinergic_Tone/G079_DAY2_g0/G079_DAY2_g0_t0.obx0.obx.bin'
save_path = '/media/ben4X/(G)Cholinergic_Tone/seizures.npy'
meta_path = '/media/ben4X/(G)Cholinergic_Tone/G079_DAY2_g0/G079_DAY2_g0_t0.obx0.obx.meta'
#catgt_dir = '/media/ben4X/(E)HPC_Acute/Processed/E078/spike_sorting/catgt_output/catgt_E078_g0' 
n_channels = 13     
eeg_channel = 4       
fs = 1000
meta = read_meta_file(meta_path)
orig_fs = float(meta['obSampRate'])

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
out = save_seizures(labeled, fs, save_path)

# obx_edges, probe_edges = load_clock_map(catgt_dir, 'E078_g0')
# out['start_probe_sec'] = obx_to_probe_time(out['start_sec'], obx_edges, probe_edges)
# out['end_probe_sec'] = obx_to_probe_time(out['end_sec'], obx_edges, probe_edges)
np.save(save_path, out, allow_pickle=True)