import numpy as np
import pandas as pd
import os

base_path = '/media/ben4X/(E)HPC_Acute/Processed/E090/spike_sorting/phy'
save_path = '/media/ben4X/(E)HPC_Acute/Processed/E090/spike_sorting/final_spikes'

spike_times = np.load(f'{base_path}/spike_times.npy')
spike_times = spike_times.flatten()
spike_clusters = np.load(f'{base_path}/spike_clusters.npy')
phy_label = pd.read_csv(f'{base_path}/cluster_group.tsv', sep = '\t')
cluster_info = pd.read_csv(f'{base_path}/cluster_info.tsv', sep = '\t')

good_units = []
for i, val in enumerate(phy_label['group']):
    if val == 'good':
        good_units.append(phy_label['cluster_id'][i])
print(f'Wow! {len(good_units)} good units found!')

bool_mask = np.isin(spike_clusters, good_units)
good_spikes = spike_times[bool_mask]
good_clusters = spike_clusters[bool_mask]

spikes = {}
for i in good_units:
    spikes_bool = i == good_clusters
    unit_times = good_spikes[spikes_bool]
    spikes[i] = unit_times

depth = cluster_info['depth']
depth_bool = np.isin(cluster_info['cluster_id'], good_units)
unit_depth = depth[depth_bool]

unit_depths = {}
for i in good_units:
    bool_mask = i == cluster_info['cluster_id']
    unit_depths[i] = depth[bool_mask].values[0]

print(f'save path: {save_path}')
os.makedirs(save_path, exist_ok = True)
np.save(f'{save_path}/spikes.npy', spikes, allow_pickle = True)
np.save(f'{save_path}/unit_depths.npy', unit_depths, allow_pickle = True)




