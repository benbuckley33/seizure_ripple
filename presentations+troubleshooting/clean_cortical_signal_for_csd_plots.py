import numpy as np
import os
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================================
# EDIT THESE PATHS / PARAMETERS
# ============================================================================
npx_lfp = '/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
seizure_times = '/media/ben3X/(E)HPC_Acute/Processed/E023/seizures.npy'
hip_ch = 300
pad_sec = 5         # seconds of context before/after each seizure for the trace grid
fs = 1000

n_examples = [2,5,6,7]       # how many seizures to print out as candidates (grid panel)
grid_ncols = 2        # layout for the trace grid

psd_fmin = 0.5        # bottom of PSD x-axis (Hz)
psd_fmax = 20         # top of PSD x-axis (Hz) -- set 10 or 20 as you like
psd_window_sec = None # None = use each seizure's own duration; or set a fixed window (s) around onset

save_path_traces = '/media/ben3X/(E)HPC_Acute/Figures/E023_seizure_trace_grid.svg'


# ============================================================================
# LOAD HIPPOCAMPAL LFP
# ============================================================================
file_size = os.path.getsize(npx_lfp)
n_samples = file_size // (384 * 4)
lfp = np.memmap(npx_lfp, dtype='float32', mode='r', shape=(n_samples, 384))
hpc_lfp = np.array(lfp[:, hip_ch])

# ============================================================================
# CONVERT RAW COUNTS -> MICROVOLTS (NP2.0 single-shank, fixed Imax/gain)
# ============================================================================
Vmax = 0.62      # imAiRangeMax from E075's .meta file
Imax = 8192      # fixed, NP2.0 single-shank (probe type 21/24)
gain = 80        # fixed, NP2.0 single-shank
bits_to_volts = Vmax / Imax / gain
hpc_lfp = hpc_lfp * bits_to_volts * 1e6  # now in microvolts

# ============================================================================
# LOAD SEIZURE TIMES, FILTER TO CLASS 1
# ============================================================================
seizure_data = np.load(seizure_times, allow_pickle=True).item()
class_mask = np.isin(seizure_data['class'], [1])
seizures = list(zip(seizure_data['start_sec'][class_mask],
                     seizure_data['end_sec'][class_mask]))
print(f"Found {len(seizures)} class 1 seizures.")



# ============================================================================
# FILTERING (same as your spectrogram script)
# ============================================================================
def lowpass(sig, cutoff, fs, order=4):
    sos = butter(order, cutoff, btype='low', output='sos', fs=fs)
    return sosfiltfilt(sos, sig)

def clean_trace(seg, fs):
    seg = lowpass(seg, cutoff=100, fs=fs)
    b, a = iirnotch(60, 30, fs)
    seg = filtfilt(b, a, seg)
    return seg

# ============================================================================
# PANEL 1: GRID OF HIPPOCAMPAL TRACES ONLY
# ============================================================================
grid_nrows = int(np.ceil(len(n_examples) / grid_ncols))
fig1 = plt.figure(figsize=(6 * grid_ncols, 2.5 * grid_nrows))
gs = gridspec.GridSpec(grid_nrows, grid_ncols, hspace=0.5, wspace=0.2)

for i, val in enumerate(n_examples):
    start_sec, end_sec = seizures[val]
    win_start = max(0, start_sec - pad_sec)
    win_end = end_sec + pad_sec
    i0 = int(round(win_start * fs))
    i1 = min(int(round(win_end * fs)), len(hpc_lfp))

    seg = hpc_lfp[i0:i1]
    seg = clean_trace(seg, fs)
    t = np.arange(len(seg)) / fs + win_start - start_sec

    ax = fig1.add_subplot(gs[i // grid_ncols, i % grid_ncols])
    ax.plot(t, seg, color='k', linewidth=0.6)
    ax.axvspan(0, end_sec - start_sec, color='red', alpha=0.08)
    ax.set_title(f'Seizure #{val} ({start_sec:.1f}\u2013{end_sec:.1f} s)', fontsize=9, loc='left')
    ax.set_xlabel('Time rel. onset (s)', fontsize=8)
    ax.set_ylabel('LFP (\u00b5V)', fontsize=8)
    ax.tick_params(labelsize=7)

fig1.suptitle('Hippocampal traces \u2014 class 1 seizures (pick your favorites)', y=1.0)
fig1.savefig(save_path_traces, dpi=300, bbox_inches='tight', transparent=True)
print(f"Saved trace grid to {save_path_traces}")
plt.show()