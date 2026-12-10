import numpy as np
import os
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.load_eeg import load_eeg
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch, resample_poly
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================================
# EDIT THESE PATHS / PARAMETERS
# ============================================================================
animal = 'E090'

# --- input files ---
raw_bin        = f'/media/ben4X/(E)HPC_Acute/Raw/{animal}/{animal}_g1/{animal}_g1_imec0/{animal}_g1_t0.imec0.ap.bin'   # raw 30 kHz int16 (hippocampal channel)
eeg_file       = f'/media/ben4X/(E)HPC_Acute/Raw/{animal}/{animal}_g1/{animal}_g1_t0.obx0.obx.bin'  # EEG (cortical, top trace)
seizure_times  = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/seizures_2.npy'
movement_path  = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/movement.npy'

# --- output files ---
save_path_psd   = f'/media/ben4X/(E)HPC_Acute/Figures/{animal}_ictal_vs_nonictal_psd.svg'
save_path_trace = f'/media/ben4X/(E)HPC_Acute/Figures/{animal}_seizure_representative_trace.svg'

# --- recording / probe ---
n_chan_saved = 385      # nSavedChans in the .meta (384 + sync is typical)
fs_raw = 30000
fs = 1000               # target rate after downsampling
Vmax = 0.62             # imAiRangeMax from .meta
Imax = 8192             # NP2.0 single-shank
gain = 80               # NP2.0 single-shank

# --- channels ---
n_channels_eeg = 13     # channels in the obx file
eeg_channel = 4         # EEG channel for the top trace
hippocampal_ch = 52    # Neuropixel channel for the bottom trace (raw 30 kHz)

# --- trace plotting ---
trace_band = (1, 50)    # bandpass for the example traces (Hz)

# --- seizure selection ---
seizure_classes = [1]
rep_seizure_idx = 10    # index into the class-filtered seizure list
pad_sec = 2             # context before/after the representative seizure

# --- PSD settings ---
psd_fmin = 0.5
psd_fmax = 20
psd_window_sec = None   # None = each seizure's own duration

# --- control (non-ictal, still) settings ---
movement_bin_width = 0.1   # s per bin
speed_thresh = 1.0         # cm/s
seizure_buffer_sec = 30
control_window_sec = 5
rng_seed = 0

# which channel to use for the PSD figure: 'hippocampal' or 'cortical'
psd_channel = 'hippocampal'

# ============================================================================
# LOAD + DOWNSAMPLE RAW DATA (two channels only)
# ============================================================================
n_samples_raw = os.path.getsize(raw_bin) // (n_chan_saved * 2)
raw = np.memmap(raw_bin, dtype='int16', mode='r', shape=(n_samples_raw, n_chan_saved))
uv_per_bit = Vmax / Imax / gain * 1e6

def load_downsampled(ch, chunk_sec=60):
    chunk = fs_raw * chunk_sec
    out = np.empty(n_samples_raw, dtype=np.float32)
    for s in range(0, n_samples_raw, chunk):
        e = min(s + chunk, n_samples_raw)
        out[s:e] = raw[s:e, ch].astype(np.float32) * uv_per_bit
    return resample_poly(out, up=1, down=fs_raw // fs).astype(np.float32)

print("Loading EEG channel...")
ctx_lfp = np.asarray(load_eeg(eeg_file, n_channels_eeg, eeg_channel), dtype=np.float32)  # already 1 kHz
print("Loading + downsampling hippocampal channel...")
hpc_lfp = load_downsampled(hippocampal_ch)
psd_lfp = hpc_lfp if psd_channel == 'hippocampal' else ctx_lfp
psd_label = f'Hippocampal (ch {hippocampal_ch})' if psd_channel == 'hippocampal' else f'EEG (ch {eeg_channel})'

# ============================================================================
# SEIZURE TIMES
# ============================================================================
seizure_data = np.load(seizure_times, allow_pickle=True).item()
class_mask = np.isin(seizure_data['class'], seizure_classes)
seizures = list(zip(seizure_data['start_sec'][class_mask],
                    seizure_data['end_sec'][class_mask]))
print(f"Found {len(seizures)} seizures of class {seizure_classes}.")
if rep_seizure_idx >= len(seizures):
    raise IndexError(f"rep_seizure_idx={rep_seizure_idx} but only {len(seizures)} seizures available.")

# ============================================================================
# FILTERS
# ============================================================================
def lowpass(sig, cutoff, fs, order=4):
    sos = butter(order, cutoff, btype='low', output='sos', fs=fs)
    return sosfiltfilt(sos, sig)

def clean_trace(seg, fs):
    seg = lowpass(seg, cutoff=100, fs=fs)
    b, a = iirnotch(60, 30, fs)
    return filtfilt(b, a, seg)

def bandpass(sig, low, high, fs, order=4):
    sos = butter(order, [low, high], btype='band', output='sos', fs=fs)
    return sosfiltfilt(sos, sig)

# ============================================================================
# ICTAL PSDs
# ============================================================================
def seizure_psds(chan_lfp, seizures, freqs_ref=None):
    out = []
    for start_sec, end_sec in seizures:
        i0 = int(round(start_sec * fs))
        if psd_window_sec is None:
            i1 = int(round(end_sec * fs))
        else:
            i1 = int(round((start_sec + psd_window_sec) * fs))
        i1 = min(i1, len(chan_lfp))
        if i1 - i0 < fs:
            continue
        seg = clean_trace(chan_lfp[i0:i1], fs)
        f, pxx = welch(seg, fs=fs, nperseg=min(len(seg), 2 * fs))
        if freqs_ref is None:
            freqs_ref = f
        out.append(np.interp(freqs_ref, f, pxx))
    return np.array(out), freqs_ref

ictal_arr, freqs_ref = seizure_psds(psd_lfp, seizures)
fmask = (freqs_ref >= psd_fmin) & (freqs_ref <= psd_fmax)

# ============================================================================
# NON-ICTAL, STILL CONTROL WINDOWS
# ============================================================================
movement = np.load(movement_path, allow_pickle=True)
n_move_bins = len(movement)
n_sec = min(int(n_move_bins * movement_bin_width), len(psd_lfp) // fs)
available = np.ones(n_sec, dtype=bool)

for s, e in zip(seizure_data['start_sec'], seizure_data['end_sec']):   # all classes
    lo = max(0, int(s - seizure_buffer_sec))
    hi = min(n_sec, int(e + seizure_buffer_sec) + 1)
    available[lo:hi] = False

bins_per_sec = int(round(1 / movement_bin_width))
for sec in range(n_sec):
    b0 = sec * bins_per_sec
    b1 = min(b0 + bins_per_sec, n_move_bins)
    if b1 <= b0 or np.any(movement[b0:b1] > speed_thresh):
        available[sec] = False

# require the whole control window to be clean
clean = available.copy()
for k in range(1, control_window_sec):
    clean[:-k] &= available[k:]
    clean[-k:] = False
candidate_starts = np.flatnonzero(clean)

n_ctrl = len(ictal_arr)
if len(candidate_starts) < n_ctrl:
    print(f"WARNING: only {len(candidate_starts)} valid control windows; requested {n_ctrl}")
rng = np.random.default_rng(rng_seed)
chosen_starts = rng.choice(candidate_starts, size=min(n_ctrl, len(candidate_starts)), replace=False)

ctrl_list = []
for st in chosen_starts:
    i0 = int(st * fs)
    i1 = i0 + control_window_sec * fs
    seg = clean_trace(psd_lfp[i0:i1], fs)
    f, pxx = welch(seg, fs=fs, nperseg=min(len(seg), 2 * fs))
    ctrl_list.append(np.interp(freqs_ref, f, pxx))
ctrl_arr = np.array(ctrl_list)

# ============================================================================
# FIGURE 1: ICTAL vs NON-ICTAL PSD
# ============================================================================
def mean_sem(a):
    return a.mean(axis=0), a.std(axis=0) / np.sqrt(a.shape[0])

im, ise = mean_sem(ictal_arr)
cm, cse = mean_sem(ctrl_arr)

fig1, ax = plt.subplots(figsize=(6, 4))
ax.plot(freqs_ref[fmask], im[fmask], color='red', linewidth=1.2, label='Ictal')
ax.fill_between(freqs_ref[fmask], (im - ise)[fmask], (im + ise)[fmask], color='red', alpha=0.15)
ax.plot(freqs_ref[fmask], cm[fmask], color='k', linewidth=1.2, label='Non-ictal, still')
ax.fill_between(freqs_ref[fmask], (cm - cse)[fmask], (cm + cse)[fmask], color='k', alpha=0.15)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Power (\u00b5V\u00b2/Hz)')
ax.set_title(f'{psd_label}: ictal vs non-ictal PSD (n={ictal_arr.shape[0]} vs {ctrl_arr.shape[0]})')
ax.legend(frameon=False)
fig1.savefig(save_path_psd, dpi=300, bbox_inches='tight', transparent=True)
print(f"Saved PSD to {save_path_psd}")
plt.show()

# ============================================================================
# FIGURE 2: REPRESENTATIVE SEIZURE (top = cortical, bottom = hippocampal)
# ============================================================================
start_sec, end_sec = seizures[rep_seizure_idx]
win_start = max(0, start_sec - pad_sec)
win_end = end_sec + pad_sec
i0 = int(round(win_start * fs))
i1 = min(int(round(win_end * fs)), len(hpc_lfp), len(ctx_lfp))
t = np.arange(i1 - i0) / fs + win_start - start_sec

fig2, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
panels = [(ctx_lfp, f'EEG (ch {eeg_channel})', 'tab:blue'),
          (hpc_lfp, f'Hippocampal (ch {hippocampal_ch})', 'tab:green')]
for ax, (chan, label, color) in zip(axes, panels):
    seg = bandpass(chan[i0:i1], trace_band[0], trace_band[1], fs)
    ax.plot(t, seg, color=color, linewidth=0.6)
    ax.axvspan(0, end_sec - start_sec, color='red', alpha=0.08)
    ax.set_ylabel(f'{label}\nLFP (\u00b5V)', fontsize=8)
    ax.tick_params(labelsize=7)
axes[-1].set_xlabel('Time rel. onset (s)', fontsize=8)
fig2.suptitle(f'Seizure #{rep_seizure_idx} ({start_sec:.1f}\u2013{end_sec:.1f} s)')
fig2.savefig(save_path_trace, dpi=300, bbox_inches='tight', transparent=True)
print(f"Saved trace to {save_path_trace}")
plt.show()