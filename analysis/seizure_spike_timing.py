import numpy as np
import json
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.load_eeg import load_eeg
from scipy.signal import butter, filtfilt, hilbert
import matplotlib.pyplot as plt
import itertools

animal_ids = ['E090']
fs = 30000
fs_eeg = 1000
n_channels = 13
eeg_channel = 4
pad_secs = 1
depth_range = (0,300)

# EEG bandpass range for extracting seizure oscillation phase (adjust to your spike-wave freq)
phase_band = (3, 7)  # Hz — matches your existing cortical-state band from ripple-seizure-analysis

# accumulate phase-at-spike-time across ALL animals, keyed by region
region_phases = {}  # region -> list of phase values (radians)

for animal in animal_ids:
    spike_times_file = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/spike_sorting/final_spikes/spikes.npy'
    unit_depth_file = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/spike_sorting/final_spikes/unit_depths.npy'
    #chan_file = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/brain_alignment/channel_locations.json'
    eeg_file = f'/media/ben4X/(E)HPC_Acute/Raw/{animal}/{animal}_g0/{animal}_g0_t0.obx0.obx.bin'
    seizure_file = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle=True).item()
    channel_positions_file = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/spike_sorting/kilosort_output/{animal}/sorter_output/channel_positions.npy'

    channels_positions = np.load(channel_positions_file)[:, 1]
    spike_times = np.load(spike_times_file, allow_pickle=True).item()
    unit_depths = np.load(unit_depth_file, allow_pickle=True).item()
    mask1 = np.isin(seizure_file['class'], [1])
    seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    eeg = load_eeg(eeg_file, n_channels, eeg_channel)

    def depth_to_channel(depth):
        return np.argmin(np.abs(channels_positions - depth))
    unit_channel_idx = {u: depth_to_channel(d) for u, d in unit_depths.items()}

    # with open(chan_file, 'r') as f:
    #     chan_loc = json.load(f)

    # per-unit region lookup (this time we DO need it, to bucket phases by region)
    # def channel_to_region(ch_idx):
    #     return chan_loc[f'channel_{ch_idx}']['brain_region']
    # unit_region = {u: channel_to_region(ch) for u, ch in unit_channel_idx.items()}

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
            if not (depth_range[0] <= unit_depths[unit_id] <= depth_range[1]):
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

            region = f'{depth_range[0]}-{depth_range[1]}um'
            region_phases.setdefault(region, []).extend(spk_phases.tolist())
            # region = unit_region[unit_id]
            # region_phases.setdefault(region, []).extend(spk_phases.tolist())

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

plt.show()


def plot_seizure_raster(seizure_idx, depth_range, pad_secs=pad_secs):
    start, end = seizures[seizure_idx]
    win_start, win_end = start - pad_secs, end + pad_secs

    # units in depth range, sorted by depth
    units = sorted(
        [u for u in spike_times if u in unit_depths
         and depth_range[0] <= unit_depths[u] <= depth_range[1]],
        key=lambda u: unit_depths[u])

    # EEG segment
    i0, i1 = int(win_start * fs_eeg), int(win_end * fs_eeg)
    seg = eeg[i0:i1]
    t_eeg = np.linspace(win_start, win_end, len(seg)) - start

    fig, (ax_eeg, ax_r) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={'height_ratios': [1, 3]})

    ax_eeg.plot(t_eeg, seg, color='k', lw=0.6)
    ax_eeg.set_ylabel('EEG')
    ax_eeg.set_title(f'Seizure {seizure_idx} | {depth_range[0]}-{depth_range[1]} um | {len(units)} units')

    for row, u in enumerate(units):
        spk = spike_times[u] / fs
        spk = spk[(spk >= win_start) & (spk <= win_end)] - start
        ax_r.vlines(spk, row - 0.4, row + 0.4, color='k', lw=0.5)

    ax_r.set_ylim(-1, len(units))
    ax_r.set_ylabel('Unit (sorted by depth)')
    ax_r.set_xlabel('Time from seizure onset (s)')

    # mark seizure start and end
    for ax in (ax_eeg, ax_r):
        ax.axvline(0, color='r', ls='--', lw=0.8)
        ax.axvline(end - start, color='r', ls='--', lw=0.8)

    fig.tight_layout()
    return fig

fig = plot_seizure_raster(0, depth_range)
plt.show()


def scroll_seizures(depth_range, start_idx=0):
    state = {'i': start_idx}
    n = len(seizures)

    start, end = seizures[state['i']]
    fig, (ax_eeg, ax_r) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={'height_ratios': [1, 3]})

    units = sorted(
        [u for u in spike_times if u in unit_depths
         and depth_range[0] <= unit_depths[u] <= depth_range[1]],
        key=lambda u: unit_depths[u])

    def draw():
        i = state['i']
        start, end = seizures[i]
        win_start, win_end = start - pad_secs, end + pad_secs

        ax_eeg.clear()
        ax_r.clear()

        i0, i1 = int(win_start * fs_eeg), int(win_end * fs_eeg)
        seg = eeg[i0:i1]
        t_eeg = np.linspace(win_start, win_end, len(seg)) - start
        ax_eeg.plot(t_eeg, seg, color='k', lw=0.6)
        ax_eeg.set_ylabel('EEG')
        ax_eeg.set_title(f'Seizure {i + 1}/{n} | {depth_range[0]}-{depth_range[1]} um | '
                         f'{len(units)} units   (left/right arrows to scroll, q to quit)')

        for row, u in enumerate(units):
            spk = spike_times[u] / fs
            spk = spk[(spk >= win_start) & (spk <= win_end)] - start
            ax_r.vlines(spk, row - 0.4, row + 0.4, color='k', lw=0.5)

        ax_r.set_ylim(-1, len(units))
        ax_r.set_ylabel('Unit (sorted by depth)')
        ax_r.set_xlabel('Time from seizure onset (s)')
        for ax in (ax_eeg, ax_r):
            ax.axvline(0, color='r', ls='--', lw=0.8)
            ax.axvline(end - start, color='r', ls='--', lw=0.8)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ('right', 'd'):
            state['i'] = min(state['i'] + 1, n - 1)
        elif event.key in ('left', 'a'):
            state['i'] = max(state['i'] - 1, 0)
        elif event.key == 'q':
            plt.close(fig)
            return
        else:
            return
        draw()

    fig.canvas.mpl_connect('key_press_event', on_key)
    draw()
    return fig

fig = scroll_seizures(depth_range)
plt.show()
from scipy.signal import find_peaks

def phase_histogram(depth_range, n_bins=36, prominence_sd=0.5, min_cycle=0.1, max_cycle=0.5):
    units = [u for u in spike_times if u in unit_depths
             and depth_range[0] <= unit_depths[u] <= depth_range[1]]

    counts = np.zeros(n_bins)
    total_cycle_time = 0.0
    n_cycles = 0
    all_phases = []

    for start, end in seizures:
        i0, i1 = int(start * fs_eeg), int(end * fs_eeg)
        seg = eeg[i0:i1].astype(float)
        if len(seg) < 10:
            continue

        # EEG spike troughs (times in seconds)
        pk, _ = find_peaks(-seg, prominence=prominence_sd * np.std(seg),
                           distance=int(min_cycle * fs_eeg))
        troughs = start + pk / fs_eeg
        if len(troughs) < 2:
            continue

        cycle_len = np.diff(troughs)
        valid = (cycle_len >= min_cycle) & (cycle_len <= max_cycle)  # drop missed/extra detections

        for u in units:
            spk = spike_times[u] / fs
            spk = spk[(spk >= troughs[0]) & (spk < troughs[-1])]
            if len(spk) == 0:
                continue
            idx = np.searchsorted(troughs, spk, side='right') - 1
            keep = valid[idx]
            idx, spk = idx[keep], spk[keep]
            phase = 360 * (spk - troughs[idx]) / cycle_len[idx]
            all_phases.append(phase)
            counts += np.histogram(phase, bins=n_bins, range=(0, 360))[0]

        total_cycle_time += cycle_len[valid].sum()
        n_cycles += valid.sum()

    all_phases = np.concatenate(all_phases)
    edges = np.linspace(0, 360, n_bins + 1)
    # rate in spikes/s/unit: time spent in each phase bin = total cycle time / n_bins
    rate = counts / (len(units) * total_cycle_time / n_bins)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(edges[:-1], rate, width=360 / n_bins, align='edge', color='k')
    ax.axhline(rate.mean(), color='gray', ls=':', lw=1)
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel('EEG cycle phase (deg; 0 = spike trough)')
    ax.set_ylabel('Rate (spikes/s/unit)')
    ax.set_title(f'{depth_range[0]}-{depth_range[1]} um | {len(units)} units | '
                 f'{n_cycles} cycles | {len(all_phases)} spikes')
    fig.tight_layout()
    return fig, all_phases

fig, phases = phase_histogram(depth_range)
fig.savefig('phase_histogram.svg', transparent=True)
plt.show()
