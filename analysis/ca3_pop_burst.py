import numpy as np 
import pandas as pd 
import json

base = '/media/ben4X/(E)HPC_Acute/Processed/E023'
spikes_fs = 30000

spikes = np.load(f'{base}/spike_sorting/final_spikes/spikes.npy', allow_pickle=True).item()
info = pd.read_csv(f'{base}/spike_sorting/kilosort_output/E023_real/sorter_output/cluster_info.tsv', sep='\t')
seizures = np.load(f'{base}/seizures.npy', allow_pickle=True).item()
ripples = np.load(f'{base}/ripples.npy', allow_pickle=True)
with open(f'{base}/brain_alignment/channel_locations.json') as f:
    chan_loc = json.load(f)

unit_channel = dict(zip(info['cluster_id'], info['ch']))
unit_region = {k: chan_loc[f'channel_{unit_channel[k]}']['brain_region'] for k in spikes}
ca3_units = [k for k, r in unit_region.items() if r.startswith('CA3')]
ca3_spikes = {k: spikes[k] / spikes_fs for k in ca3_units} 
print(len(ca3_spikes.keys()))
print(ripples)

seizure_times = seizures['start_sec']


