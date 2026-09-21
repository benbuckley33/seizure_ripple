import numpy as np
import json
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.load_eeg import load_eeg
from scipy.signal import butter, filtfilt, hilbert
import matplotlib.pyplot as plt
import itertools

animal_ids = ['E023', 'E075', 'E078']
fs = 30000
fs_eeg = 1000
n_channels = 13
eeg_channel = 2
pad_secs = 1

# EEG bandpass range for extracting seizure oscillation phase (adjust to your spike-wave freq)
phase_band = (3, 7)  # Hz — matches your existing cortical-state band from ripple-seizure-analysis

# accumulate phase-at-spike-time across ALL animals, keyed by region
region_phases = {}  # region -> list of phase values (radians)

for animal in animal_ids:
    spike_times_file = f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/spike_sorting/final_spikes/spikes.npy'
    unit_depth_file = f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/spike_sorting/final_spikes/unit_depths.npy'
    chan_file = f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/brain_alignment/channel_locations.json'
    eeg_file = f'/media/ben3X/(E)HPC_Acute/Raw/{animal}/{animal}_real_g0/{animal}_real_g0_t0.obx0.obx.bin'
    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle=True).item()
    channel_positions_file = f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/spike_sorting/kilosort_output/{animal}_real/sorter_output/channel_positions.npy'

    channels_positions = np.load(channel_positions_file)[:, 1]
    spike_times = np.load(spike_times_file, allow_pickle=True).item()
    unit_depths = np.load(unit_depth_file, allow_pickle=True).item()
    mask1 = np.isin(seizure_file['class'], [1])
    seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    eeg = load_eeg(eeg_file, n_channels, eeg_channel)

    def depth_to_channel(depth):
        return np.argmin(np.abs(channels_positions - depth))
    unit_channel_idx = {u: depth_to_channel(d) for u, d in unit_depths.items()}

    with open(chan_file, 'r') as f:
        chan_loc = json.load(f)

    # per-unit region lookup (this time we DO need it, to bucket phases by region)
    def channel_to_region(ch_idx):
        return chan_loc[f'channel_{ch_idx}']['brain_region']
    unit_region = {u: channel_to_region(ch) for u, ch in unit_channel_idx.items()}

    # --- bandpass filter for phase extraction ---
    b, a = butter(2, [phase_band[0], phase_band[1]], btype='band', fs=fs_eeg)

    for start, end in seizures:
        win_start, win_end = start - pad_secs, end + pad_secs
        eeg_start_idx = int(win_start * fs_eeg)
        eeg_end_idx = int(win_end * fs_eeg)
        seizure_eeg = eeg[eeg_start_idx:eeg_end_idx]

        if len(seizure_eeg) < 10:  # skip degenerate windows near recording edges
            continue

        filtered = filtfilt(b, a, seizure_eeg)
        analytic = hilbert(filtered)
        phase = np.angle(analytic)  # radians, -pi to pi
        t_eeg = np.linspace(win_start, win_end, len(seizure_eeg))

        for unit_id, spks in spike_times.items():
            if unit_id not in unit_depths:
                continue
            spk_sec = spks / fs
            mask = (spk_sec >= win_start) & (spk_sec <= win_end)
            spk_t = spk_sec[mask]
            if len(spk_t) == 0:
                continue

            # phase at each spike time, via nearest-sample lookup into the EEG phase trace
            spk_phase_idx = np.searchsorted(t_eeg, spk_t)
            spk_phase_idx = np.clip(spk_phase_idx, 0, len(phase) - 1)
            spk_phases = phase[spk_phase_idx]

            region = unit_region[unit_id]
            region_phases.setdefault(region, []).extend(spk_phases.tolist())

def plot_phase_polar(region, phases, n_bins=24):
    phases = np.array(phases)
    counts, bin_edges = np.histogram(phases, bins=n_bins, range=(-np.pi, np.pi))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    width = bin_edges[1] - bin_edges[0]

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection='polar')
    ax.bar(bin_centers, counts, width=width, bottom=0, alpha=0.7)
    ax.set_title(f'{region} spike phase (n={len(phases)} spikes)')

    # mean resultant vector (circular mean + vector strength) — standard phase-locking summary
    mean_vec = np.mean(np.exp(1j * phases))
    mean_angle = np.angle(mean_vec)
    resultant_len = np.abs(mean_vec)  # 0 = no locking, 1 = perfect locking
    ax.annotate('', xy=(mean_angle, resultant_len * counts.max()), xytext=(0, 0),
                arrowprops=dict(facecolor='red', width=2))
    return fig, resultant_len

for region, phases in region_phases.items():
    fig, r = plot_phase_polar(region, phases)
    print(f'{region}: resultant length = {r:.3f}')
    plt.savefig(f'phase_polar_{region}.svg', transparent=True)





