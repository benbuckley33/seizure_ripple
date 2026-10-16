import sys
sys.path.append('/home/ben/Documents/ripseiz')
from functions.get_movement import get_movement
from functions.read_meta_file import read_meta_file
from functions.obx_to_probe_time import load_clock_map


data = '/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_t0.obx0.obx.bin'
save_path = '/media/ben3X/(E)HPC_Acute/Processed/E078/movement.npy'
meta_path = '/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_t0.obx0.obx.meta'
catgt_dir = '/media/ben3X/(E)HPC_Acute/Processed/E078/spike_sorting/catgt_output/catgt_E078_g0'

meta = read_meta_file(meta_path)
fs = float(meta['obSampRate'])
obx_edges, probe_edges = load_clock_map(catgt_dir, 'E078_g0')
get_movement(data, save_path, fs, obx_edges, probe_edges)