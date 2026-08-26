import sys
sys.path.append('/home/ben/Documents/sleizure')
import os
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, resample
from scipy.stats import zscore
import matplotlib.pyplot as plt

# ====================================================================================
# Animals / params
# ====================================================================================
animals = {
    'E023': {
        'hip_ch': [130, 163],
        'raw_cort': '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.bin',
    },
    'E078': {
        'hip_ch': [130, 160],
        'raw_cort': '/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_t0.obx0.obx.bin',
    },
}

base = '/media/ben3X/(E)HPC_Acute'
fs = 1000
n_total_ch = 384  # 384 data channels + 1 sync channel, per convert_to_lfp
                   # NOTE: if any animal used the 1536-ch probe, that one needs 1540 instead

n_channels = 13
eeg_channel = 2
orig_fs = 30303
counts_to_volts = 5 / 32768
amp_gain = 2000

non_seizure_window_sec = 3.0  # centered on ripple midpoint

save_path = f'{base}/Figures/pooled_ripple_power_vs_cortical_power.svg'

# ====================================================================================
# Helpers
# ====================================================================================
def bandpass(sig, lfreq, hfreq, filt_order, fs):
    sos = butter(filt_order, [lfreq, hfreq], btype='bandpass', output='sos', fs=fs)
    return sosfiltfilt(sos, sig, axis=0)

def hilbert_power_zscore(filt_sig):
    # power = square of the Hilbert envelope, z-scored per channel
    analytic = hilbert(filt_sig, axis=0)
    power = np.abs(analytic) ** 2
    return power

def load_eeg(bin_path, n_channels, eeg_channel):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    target_samples = int(round(len(eeg) / (orig_fs / fs)))
    ds_eeg = resample(eeg, target_samples)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds_eeg

def overlapping_seizure(rip_start_sec, rip_end_sec, seizures):
    for sz_start, sz_end in seizures:
        if rip_start_sec <= sz_end and rip_end_sec >= sz_start:
            return (sz_start, sz_end)
    return None

# ====================================================================================
# Pool across animals
# ====================================================================================
all_rip_power = []
all_cort_power = []
all_during_seizure = []
all_animal_id = []

for animal, info in animals.items():
    print(f'--- {animal} ---')
    hip_ch = info['hip_ch']
    npx_lfp = f'{base}/Processed/{animal}/{animal}_lfp.npy'
    ripple_times = f'{base}/Processed/{animal}/ripples.npy'
    seizure_times = f'{base}/Processed/{animal}/seizures.npy'
    raw_cort = info['raw_cort']

    # --- hippocampal ripple power ---
    file_size = os.path.getsize(npx_lfp)
    n_samples = file_size // (n_total_ch * 4)
    lfp = np.memmap(npx_lfp, dtype='float32', mode='r', shape=(n_samples, n_total_ch))
    hpc_lfp = np.asarray(lfp[:, hip_ch])
    rip_band = bandpass(hpc_lfp, 100, 250, 4, fs)
    rip_power = hilbert_power_zscore(rip_band)  # shape (n_samples, len(hip_ch))

    ripples = np.load(ripple_times, allow_pickle=True)

    # --- cortical 3-7Hz power ---
    eeg = load_eeg(raw_cort, n_channels, eeg_channel)
    eeg = eeg * counts_to_volts / amp_gain * 1e6
    cort_band = bandpass(eeg, 3, 7, 4, fs)
    cort_power = hilbert_power_zscore(cort_band)  # shape (n_samples,)

    # --- seizures ---
    seizure_data = np.load(seizure_times, allow_pickle=True).item()
    class_mask = np.isin(seizure_data['class'], [1])
    seizures = list(zip(seizure_data['start_sec'][class_mask], seizure_data['end_sec'][class_mask]))

    n_cort_samples = len(cort_power)

    for (start_samp, end_samp, rip_chans) in ripples:
        start_samp = int(start_samp)
        end_samp = int(end_samp)
        if end_samp <= start_samp:
            continue

        window = rip_power[start_samp:end_samp, :]
        best_ch = np.argmax(np.max(window, axis=0))
        rip_val = np.max(rip_power[start_samp:end_samp, best_ch])

        rip_start_sec = start_samp / fs
        rip_end_sec = end_samp / fs
        sz_match = overlapping_seizure(rip_start_sec, rip_end_sec, seizures)

        if sz_match is not None:
            sz_start, sz_end = sz_match
            cort_start_samp = max(0, int(sz_start * fs))
            cort_end_samp = min(n_cort_samples, int(sz_end * fs))
            is_seizure = True
        else:
            rip_mid_sec = (rip_start_sec + rip_end_sec) / 2
            cort_start_samp = max(0, int((rip_mid_sec - non_seizure_window_sec / 2) * fs))
            cort_end_samp = min(n_cort_samples, int((rip_mid_sec + non_seizure_window_sec / 2) * fs))
            is_seizure = False

        if cort_end_samp <= cort_start_samp:
            continue

        cort_val = np.mean(cort_power[cort_start_samp:cort_end_samp])

        all_rip_power.append(rip_val)
        all_cort_power.append(cort_val)
        all_during_seizure.append(is_seizure)
        all_animal_id.append(animal)

all_rip_power = np.array(all_rip_power)
all_cort_power = np.array(all_cort_power)
all_during_seizure = np.array(all_during_seizure)
all_animal_id = np.array(all_animal_id)

# ====================================================================================
# Plot (pooled across animals)
# ====================================================================================
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(all_cort_power[~all_during_seizure], all_rip_power[~all_during_seizure],
           color='gray', alpha=0.5, s=20, label='Non-seizure')
ax.scatter(all_cort_power[all_during_seizure], all_rip_power[all_during_seizure],
           color='red', alpha=0.7, s=20, label='During seizure')
ax.set_xlabel('Cortical 3-7Hz power (z-score)')
ax.set_ylabel('Ripple power, peak (z-score)')
ax.set_title('Ripple power vs. cortical theta/delta power (pooled across animals)')
ax.legend()
fig.tight_layout()
fig.savefig(save_path, format='svg', transparent=True)
plt.close(fig)

for animal in animals:
    mask = all_animal_id == animal
    print(f'{animal}: {mask.sum()} ripples, {all_during_seizure[mask].sum()} during seizure')
print(f'Total: {len(all_during_seizure)} ripples, {all_during_seizure.sum()} during seizure')
print(f'SVG saved to {save_path}')