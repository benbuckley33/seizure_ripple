import numpy as np
import sys
sys.path.append('/home/ben/Documents/ripseiz/functions')
from read_meta_file import read_meta_file


meta_path = '/media/ben4X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.meta'
dir = '/media/ben4X/(E)HPC_Acute/Processed/E023/spike_sorting/catgt_output/catgt_E023_real_g0'
obx_edges = np.loadtxt(f'{dir}/E023_real_g0_tcat.obx0.obx.xd_12_6_500.txt')
probe_time = np.loadtxt(f'{dir}/obx_edges_in_probe_time.txt')
meta = read_meta_file(meta_path)
print(meta)

fs = int(meta['obSampRate'])
file_size = int(meta['fileSizeBytes'])
saved_channels = int(meta['nSavedChans'])
n_samples = file_size / (saved_channels* 2)
t_obx = np.arange(n_samples) / fs 
t_probe = np. interp(t_obx, obx_edges, probe_time)
drift_ms = (probe_time - obx_edges) * 1000
import matplotlib.pyplot as plt
plt.plot(obx_edges / 60, drift_ms)
plt.xlabel('Time (min)')
plt.ylabel('Offset in ms (probe - obx)')
plt.show()