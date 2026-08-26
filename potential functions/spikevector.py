#I think this was some way to just take the "good units from phy so i could plot them in a raster"
import numpy as np
import pandas as pd


filepath = '/media/ben3X/SPIKE_SORTING/MS/phy/ms9_karpov/'
orig_spike_times = np.load(filepath + 'spike_times.npy').squeeze()
orig_spike_clusters = np.load(filepath + 'spike_clusters.npy')
cluster_info = pd.read_csv(filepath + 'cluster_group.tsv', sep = '\t')

mask = cluster_info['group'] == 'noise'
noise_units = (cluster_info['cluster_id'][mask].to_numpy())

keepmask = ~np.isin(orig_spike_clusters,noise_units)
spike_clusters = orig_spike_clusters[keepmask]
spike_times = orig_spike_times[keepmask]
unit_ids = np.unique(spike_clusters)

unit_spikes = {}
for unit in unit_ids:
    unit_mask = spike_clusters == unit
    unit_times = spike_times[unit_mask]
    unit_spikes[unit] = unit_times
np.save('/media/ben3X/SPIKE_SORTING/MS/final_spikes/ms9_karpov_unit_spikes.npy', unit_spikes)