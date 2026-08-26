import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# ---------- SET YOUR PATHS ----------
kilosort_dir_probe1 = '/home/ben/kilosort4_output/sorter_output'
kilosort_dir_probe2 = '/home/ben/kilosort4_output1/sorter_output'
sampling_rate = 30000 

# ---------- HELPER FUNCTION ----------
def load_good_units(kilosort_dir):
    # Load spike times and cluster assignments
    spike_times = np.load(os.path.join(kilosort_dir, 'spike_times.npy')).squeeze()
    spike_clusters = np.load(os.path.join(kilosort_dir, 'spike_clusters.npy')).squeeze()

    # Load cluster_group.tsv
    cluster_group = pd.read_csv(os.path.join(kilosort_dir, 'cluster_group.tsv'), sep='\t')

    # Find the relevant column names
    # Some versions use "cluster_id", others "cluster_ids" or "id"
    id_col = [c for c in cluster_group.columns if 'id' in c.lower()][0]
    label_col = [c for c in cluster_group.columns if 'label' in c.lower() or 'group' in c.lower()][0]

    # Get "good" clusters
    good_clusters = cluster_group.loc[
        cluster_group[label_col].str.lower() == 'good', id_col
    ].values

    # Collect spike times for good clusters only
    good_spikes = []
    for cid in good_clusters:
        times = spike_times[spike_clusters == cid] / sampling_rate  # convert samples → seconds
        good_spikes.append(times)

    return good_spikes

# ---------- LOAD DATA ----------
good_spikes_probe1 = load_good_units(kilosort_dir_probe1)
good_spikes_probe2 = load_good_units(kilosort_dir_probe2)

# ---------- PLOT RASTER ----------
plt.figure(figsize=(10, 8))

# Plot probe 1
offset = 0
for i, st in enumerate(good_spikes_probe1):
    plt.vlines(st, offset + i, offset + i + 0.8, color='k', linewidth=0.5)

# Plot probe 2 stacked after probe 1
offset += len(good_spikes_probe1) + 5  # small gap between probes
for i, st in enumerate(good_spikes_probe2):
    plt.vlines(st, offset + i, offset + i + 0.8, color='teal', linewidth=0.5)

plt.xlabel('Time (s)')
plt.ylabel('Unit #')
plt.title('Raster Plot of Good Units (Probe 1 = black, Probe 2 = teal)')
plt.tight_layout()
plt.savefig('twoprobe_raster.png')