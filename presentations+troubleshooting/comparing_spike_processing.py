import numpy as np
import matplotlib.pyplot as plt
import json
import pandas as pd
import itertools
from scipy.ndimage import gaussian_filter1d

#====================================================================================================
#File locations + Loading
#====================================================================================================
old_sorting_file = '/media/ben4X/(E)HPC_Acute/Processed/E023/spike_sorting/final_spikes/spikes.npy'
old_sorting_depths = '/media/ben4X/(E)HPC_Acute/Processed/E023/spike_sorting/phy/cluster_info.tsv'
new_sorting_file = '/media/ben4X/(E)HPC_Acute/Processed/E023/spike_sorting/final_spikes_permissive/spikes.npy'
new_sorting_depths = '/media/ben4X/(E)HPC_Acute/Processed/E023/spike_sorting/kilosort_output/E023_real/sorter_output/cluster_info.tsv'
seizures = '/media/ben4X/(E)HPC_Acute/Processed/E023/seizures.npy'
chan_file = '/media/ben4X/(E)HPC_Acute/Processed/E023/brain_alignment/channel_locations.json'
spikes_fs = 30000


old = np.load(old_sorting_file, allow_pickle = True).item()
new = np.load(new_sorting_file, allow_pickle = True).item()
seizures = np.load(seizures, allow_pickle = True).item()
seizure_start = seizures['start_sec'][5]
seizure_samples = int(seizure_start * spikes_fs)

old_amp = pd.read_csv(old_sorting_depths, sep = '\t')
new_amp = pd.read_csv(new_sorting_depths, sep = '\t')


unit_channel = dict(zip(old_amp['cluster_id'], old_amp['ch']))
with open(chan_file, 'r') as f:
        chan_loc = json.load(f)

#====================================================================================================
#Old unit sorting raster plotting
#====================================================================================================
kept_units = {}
for k, v in old.items():
    s = seizure_samples - 30000
    e = seizure_samples + 90000
    mask = (v > s) & (v < e)
    kept_units[k] = (v[mask] - seizure_samples) / spikes_fs

unit_location = []
cont_units = []
for v in kept_units:
    unit_location.append(chan_loc[f'channel_{unit_channel[v]}']['brain_region'])

for region, group in itertools.groupby(enumerate(unit_location), key = lambda pair:pair[1]):
    group = list(group)
    start_idx = group[0][0]
    end_idx = group[-1][0] + 1
    cont_units.append((region, start_idx, end_idx))

fig, (ax_sidebar, ax) = plt.subplots(1, 2, sharey = True, figsize = (10,6), gridspec_kw={'width_ratios': [1,20]})

for i, (k, times) in enumerate(kept_units.items()):
    ax.vlines(times, i, i + 0.8)
ax.axvline(0, color = 'r')


unique_regions = sorted(set(region for region, _, _ in cont_units))
cmap = plt.colormaps['tab20']
region_colors = {}
for i, region in enumerate(unique_regions):
    region_colors[region] = cmap(i / len(unique_regions))

for region, y_start, y_end in cont_units:
    y_center = (y_end + y_start) / 2
    ax_sidebar.axhspan(y_start,y_end, alpha = 0.4, color = region_colors[region])
    if (y_end - y_start) >= 5:
        ax_sidebar.text(0.5, y_center, region, ha = 'center', va = 'center')
    ax_sidebar.set_xlim(0,1)
    ax_sidebar.set_xticks([])
    ax_sidebar.set_yticks([])

plt.show()
#====================================================================================================
#New unit sorting raster plotting
#====================================================================================================
unit_channel = dict(zip(new_amp['cluster_id'], new_amp['ch']))
kept_units = {}
for k, v in new.items():
    s = seizure_samples - 30000
    e = seizure_samples + 90000
    mask = (v > s) & (v < e)
    kept_units[k] = (v[mask] - seizure_samples) / spikes_fs

for i, (k, times) in enumerate(kept_units.items()):
    plt.vlines(times, i, i + 0.8)
plt.axvline(0, color = 'r')

unit_location = []
cont_units = []
for v in kept_units:
    unit_location.append(chan_loc[f'channel_{unit_channel[v]}']['brain_region'])

for region, group in itertools.groupby(enumerate(unit_location), key = lambda pair:pair[1]):
    group = list(group)
    start_idx = group[0][0]
    end_idx = group[-1][0] + 1
    cont_units.append((region, start_idx, end_idx))

fig, (ax_sidebar, ax) = plt.subplots(1, 2, sharey = True, figsize = (10,6), gridspec_kw={'width_ratios': [1,20]})

for i, (k, times) in enumerate(kept_units.items()):
    ax.vlines(times, i, i + 0.8)
ax.axvline(0, color = 'r')


unique_regions = sorted(set(region for region, _, _ in cont_units))
cmap = plt.colormaps['tab20']
region_colors = {}
for i, region in enumerate(unique_regions):
    region_colors[region] = cmap(i / len(unique_regions))

for region, y_start, y_end in cont_units:
    y_center = (y_end + y_start) / 2
    ax_sidebar.axhspan(y_start,y_end, alpha = 0.4, color = region_colors[region])
    if (y_end - y_start) >= 5:
        ax_sidebar.text(0.5, y_center, region, ha = 'center', va = 'center')
    ax_sidebar.set_xlim(0,1)
    ax_sidebar.set_xticks([])
    ax_sidebar.set_yticks([])

plt.show()

#====================================================================================================
#Histogram plots old
#====================================================================================================
# bin_size = 0.025
# bins = np.arange(-1, 3 + bin_size, bin_size)

# region = 'CA1'
# region_units = []
# for k, r in zip(kept_units, unit_location):
#     if r == region:
#         region_units.append(kept_units[k])
# all_times = np.concatenate(region_units)

# counts, edges = np.histogram(all_times, bins = bins)
# smoothed = gaussian_filter1d(counts, sigma = 2)
# centers = edges[:-1] + bin_size / 2
# plt.plot(centers, smoothed)
# plt.axvline(0, color = 'r')
# plt.show()
#====================================================================================================
#Histogram plots new
#====================================================================================================
bin_size = 0.025
bins = np.arange(-1, 3 + bin_size, bin_size)

region = 'SSp'
region_units = []
for k, r in zip(kept_units, unit_location):
    if r.startswith(region):
        region_units.append(kept_units[k])
all_times = np.concatenate(region_units)

counts, edges = np.histogram(all_times, bins = bins)
smoothed = gaussian_filter1d(counts, sigma = 2)
centers = edges[:-1] + bin_size / 2
plt.plot(centers, smoothed)
plt.axvline(0, color = 'r')
plt.show()