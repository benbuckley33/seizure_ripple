import sys
sys.path.append('/home/ben/Documents/sleizure')
import numpy as np
import os
from scipy.signal import resample, spectrogram
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================================
# EDIT THESE PATHS / PARAMETERS
# ============================================================================
npx_lfp = '/media/ben4X/(E)HPC_Acute/Processed/E075/E075_lfp.npy'            # Neuropixels LFP binary
raw_cort = '/media/ben4X/(E)HPC_Acute/Raw/E075/E075_real_g0/E075_real_g0_t0.obx0.obx.bin' # cortical EEG binary
seizure_times = '/media/ben4X/(E)HPC_Acute/Processed/E075/seizures.npy'
hip_ch = 100          # hippocampal channel index into the 384-channel probe
seiz_idx = 8        # which class-1 seizure to plot
pad_sec = 10          # seconds of context before/after the seizure
freq_max = 40         # top of frequency axis on spectrograms (Hz)
nperseg = 512        # STFT window length (samples), fs = 1000 -> 0.512 s
noverlap = int(nperseg * 0.9)
save_path = None  # set None to skip saving

n_channels = 13
eeg_channel = 2
orig_fs = 30303
fs = 1000  # both eeg (after resample) and hpc lfp end up at this rate

# ============================================================================
# LOAD HIPPOCAMPAL LFP
# ============================================================================
file_size = os.path.getsize(npx_lfp)
n_samples = file_size // (384 * 4)
lfp = np.memmap(npx_lfp, dtype='float32', mode='r', shape=(n_samples, 384))
hpc_lfp = np.array(lfp[:, hip_ch])  # pull into memory, not a memmap slice

# ============================================================================
# LOAD CORTICAL EEG
# ============================================================================
def load_eeg(bin_path, n_channels, eeg_channel):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    target_samples = int(round(len(eeg) / (orig_fs / 1000)))
    ds_eeg = resample(eeg, target_samples)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds_eeg

counts_to_volts = 5 / 32768
amp_gain = 2000
eeg = load_eeg(raw_cort, n_channels, eeg_channel)
eeg = eeg * counts_to_volts / amp_gain * 1e6

# ============================================================================
# LOAD SEIZURE TIMES, FILTER TO CLASS 1
# ============================================================================
seizure_data = np.load(seizure_times, allow_pickle=True).item()
class_mask = np.isin(seizure_data['class'], [1])
seizures = list(zip(seizure_data['start_sec'][class_mask],
                     seizure_data['end_sec'][class_mask]))

print(f"Found {len(seizures)} class 1 seizures.")

# ============================================================================
# BUILD FIGURE: A = traces, B = spectrograms
# ============================================================================
start_sec, end_sec = seizures[seiz_idx]
win_start = max(0, start_sec - pad_sec)
win_end = end_sec + pad_sec

i0 = int(round(win_start * fs))
i1 = int(round(win_end * fs))
i1 = min(i1, len(eeg), len(hpc_lfp))

cort_seg = eeg[i0:i1]
hpc_seg = hpc_lfp[i0:i1]
t = np.arange(len(cort_seg)) / fs + win_start
t0_rel = t - start_sec


from scipy.signal import butter, sosfiltfilt

def lowpass(sig, cutoff, fs, order=4):
    sos = butter(order, cutoff, btype='low', output='sos', fs=fs)
    return sosfiltfilt(sos, sig)

hpc_seg_plot = lowpass(hpc_seg, cutoff=100, fs=fs)  # keep up to 100 Hz

from scipy.signal import iirnotch, filtfilt
b, notch_a = iirnotch(60, 30, fs)
hpc_seg_plot = filtfilt(b, notch_a, hpc_seg_plot)






f_cort, t_cort, Sxx_cort = spectrogram(cort_seg, fs=fs, nperseg=nperseg, noverlap=noverlap)
f_hpc, t_hpc, Sxx_hpc = spectrogram(hpc_seg, fs=fs, nperseg=nperseg, noverlap=noverlap)

Sxx_cort_db = 10 * np.log10(Sxx_cort + 1e-12)
Sxx_hpc_db = 10 * np.log10(Sxx_hpc + 1e-12)

t_cort_rel = t_cort + win_start - start_sec
t_hpc_rel = t_hpc + win_start - start_sec

fmask_c = f_cort <= freq_max
fmask_h = f_hpc <= freq_max

fig = plt.figure(figsize=(10, 8))
gs = gridspec.GridSpec(4, 1, height_ratios=[1, 1, 1.3, 1.3], hspace=0.15)

ax_cort_trace = fig.add_subplot(gs[0])
ax_hpc_trace = fig.add_subplot(gs[1], sharex=ax_cort_trace)
ax_cort_spec = fig.add_subplot(gs[2], sharex=ax_cort_trace)
ax_hpc_spec = fig.add_subplot(gs[3], sharex=ax_cort_trace)

xlim = (t0_rel[0], t0_rel[-1])
ax_cort_trace.set_xlim(xlim)


# --- Panel A: traces ---
ax_cort_trace.plot(t0_rel, cort_seg, color='k', linewidth=0.6)
ax_cort_trace.set_ylabel('Cortical\nEEG (\u00b5V)')
ax_cort_trace.axvspan(0, end_sec - start_sec, color='red', alpha=0.08)
ax_cort_trace.set_title(f'Class 1 seizure #{seiz_idx} ({start_sec:.1f}\u2013{end_sec:.1f} s)', loc='left')
plt.setp(ax_cort_trace.get_xticklabels(), visible=False)

ax_hpc_trace.plot(t0_rel, hpc_seg_plot, color='k', linewidth=0.6)
ax_hpc_trace.set_ylabel('Hippocampal\nLFP (a.u.)')
ax_hpc_trace.axvspan(0, end_sec - start_sec, color='red', alpha=0.08)
plt.setp(ax_hpc_trace.get_xticklabels(), visible=False)

# --- Panel B: spectrograms ---
im1 = ax_cort_spec.pcolormesh(t_cort_rel, f_cort[fmask_c], Sxx_cort_db[fmask_c, :],
                               shading='gouraud', cmap='turbo', vmin=-20, vmax=50,
                               rasterized=True)
ax_cort_spec.set_ylabel('Cortical\nFreq (Hz)')
ax_cort_spec.axvline(0, color='w', linestyle='--', linewidth=0.8)
ax_cort_spec.axvline(end_sec - start_sec, color='w', linestyle='--', linewidth=0.8)
plt.setp(ax_cort_spec.get_xticklabels(), visible=False)
cbar1 = fig.colorbar(im1, ax=ax_cort_spec, pad=0.01)
cbar1.set_label('dB')

im2 = ax_hpc_spec.pcolormesh(t_hpc_rel, f_hpc[fmask_h], Sxx_hpc_db[fmask_h, :],
                              shading='gouraud', cmap='jet', vmin=-20, vmax=50, rasterized = True)
ax_hpc_spec.set_ylabel('Hippocampal\nFreq (Hz)')
ax_hpc_spec.axvline(0, color='w', linestyle='--', linewidth=0.8)
ax_hpc_spec.axvline(end_sec - start_sec, color='w', linestyle='--', linewidth=0.8)
cbar2 = fig.colorbar(im2, ax=ax_hpc_spec, pad=0.01)
cbar2.set_label('dB')

ax_hpc_spec.set_xlabel('Time relative to seizure onset (s)')

if save_path is not None:
    #fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved figure to {save_path}")

plt.show()

#fig.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/hip_cort_seiz.svg', dpi = 300, transparent=True)



# ============================================================================
# PANEL C: PERI-ICTAL SPEED
# ============================================================================
movement_bin_width = .1  # <-- fill in, seconds per bin
movement_path = '/media/ben3X/(E)HPC_Acute/Processed/E075/movement.npy'

movement = np.load(movement_path, allow_pickle=True)

mv_start_bins = int((start_sec - pad_sec) / movement_bin_width)
mv_end_bins = int((start_sec + pad_sec) / movement_bin_width)

if mv_start_bins < 0 or mv_end_bins > len(movement):
    raise ValueError(f"Window for seizure #{seiz_idx} falls outside available movement data "
                      f"(bins {mv_start_bins}:{mv_end_bins}, movement has {len(movement)} bins)")

speed_seg = movement[mv_start_bins:mv_end_bins]
speed_time = np.arange(-pad_sec, pad_sec, movement_bin_width)[:len(speed_seg)]

fig2, ax_speed = plt.subplots(figsize=(10, 3))
ax_speed.plot(speed_time, speed_seg, color='black', linewidth=0.8)
ax_speed.axvspan(0, end_sec - start_sec, color='red', alpha=0.08)
ax_speed.set_ylabel('Speed (cm/s)')
ax_speed.set_xlabel('Time relative to seizure onset (s)')
ax_speed.set_title(f'E075 seizure #{seiz_idx} peri-ictal speed')
ax_speed.set_ylim(0,5)
plt.show()
#fig2.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/E075_seiz{seiz_idx}_movement.svg', dpi=300, transparent=True)


