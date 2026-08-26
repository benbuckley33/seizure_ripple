import numpy as np
from scipy.signal import resample
import matplotlib.pyplot as plt

# ============================================================================
# PATHS
# ============================================================================
raw_cort = '/media/ben3X/(E)HPC_Acute/Raw/E075/E075_real_g0/E075_real_g0_t0.obx0.obx.bin'
seizure_times = '/media/ben3X/(E)HPC_Acute/Processed/E075/seizures.npy'
ripple_times = '/media/ben3X/(E)HPC_Acute/Processed/E075/ripples.npy'
save_path = '/media/ben3X/(E)HPC_Acute/Processed/E075/seizure2_cortical.svg'

seiz_idx = 2
pad_sec = 5  # seconds of padding before/after the seizure window
fs = 1000    # working sample rate (matches your other scripts)

# ============================================================================
# LOAD CORTICAL EEG
# ============================================================================
n_channels = 13
eeg_channel = 2
orig_fs = 30303
counts_to_volts = 5 / 32768
amp_gain = 2000

def load_eeg(bin_path, n_channels, eeg_channel):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    target_samples = int(round(len(eeg) / (orig_fs / 1000)))
    ds_eeg = resample(eeg, target_samples)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds_eeg

eeg = load_eeg(raw_cort, n_channels, eeg_channel)
eeg = eeg * counts_to_volts / amp_gain * 1e6  # -> uV

# ============================================================================
# LOAD SEIZURE TIMES (class 1 only)
# ============================================================================
seizure_data = np.load(seizure_times, allow_pickle=True).item()
class_mask = np.isin(seizure_data['class'], [1])
seizures = list(zip(seizure_data['start_sec'][class_mask],
                     seizure_data['end_sec'][class_mask]))
print(f"Found {len(seizures)} class 1 seizures.")

# ============================================================================
# LOAD RIPPLE TIMES (stored in samples at fs)
# ============================================================================
ripples = np.load(ripple_times, allow_pickle=True)

# ============================================================================
# BUILD WINDOW FOR THE CHOSEN SEIZURE
# ============================================================================
start_sec, end_sec = seizures[seiz_idx]
win_start = max(0, start_sec - pad_sec)
win_end = end_sec + pad_sec
i0 = int(round(win_start * fs))
i1 = int(round(win_end * fs))
i1 = min(i1, len(eeg))
cort_seg = eeg[i0:i1]
t = np.arange(len(cort_seg)) / fs + win_start

# ============================================================================
# PLOT
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(t, cort_seg, color='k', linewidth=0.5)
ax.set_title(f'Seizure {seiz_idx} - Raw Cortical EEG')
ax.set_xlabel('Time (s)')
ax.set_ylabel('uV')

# seizure vspan (red)
ax.axvspan(start_sec, end_sec, color='red', alpha=0.3, label='seizure')

# ripple vspans (green) - only those overlapping the plotted window
rip_label_used = False
for rip_start_samp, rip_end_samp, rip_chans in ripples:
    rip_start_sec = rip_start_samp / fs
    rip_end_sec = rip_end_samp / fs
    if rip_end_sec >= win_start and rip_start_sec <= win_end:
        label = 'ripple' if not rip_label_used else None
        ax.axvspan(rip_start_sec, rip_end_sec, color='green', alpha=0.3, label=label)
        rip_label_used = True

ax.legend(loc='upper right')
fig.tight_layout()
fig.savefig(save_path, format='svg', transparent=True)
plt.close(fig)
print(f'SVG saved to {save_path}')