import numpy as np
import os
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================================
# EDIT THESE PATHS / PARAMETERS
# ============================================================================
npx_lfp = '/media/ben4X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
seizure_times = '/media/ben4X/(E)HPC_Acute/Processed/E023/seizures.npy'
hip_ch = 160
pad_sec = 2         # seconds of context before/after each seizure for the trace grid
fs = 1000

n_examples = 10       # how many seizures to print out as candidates (grid panel)
grid_ncols = 2        # layout for the trace grid

psd_fmin = 0.5        # bottom of PSD x-axis (Hz)
psd_fmax = 20         # top of PSD x-axis (Hz) -- set 10 or 20 as you like
psd_window_sec = None # None = use each seizure's own duration; or set a fixed window (s) around onset

save_path_traces = '/media/ben4X/(E)HPC_Acute/Figures/E078_seizure_trace_grid.svg'
save_path_psd = '/media/ben4X/(E)HPC_Acute/Figures/E078_seizure_avg_psd.svg'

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

n_examples = min(n_examples, len(seizures))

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

def bandpass(sig, low, high, fs, order=4):
    sos = butter(order, [low, high], btype='band', output='sos', fs=fs)
    return sosfiltfilt(sos, sig)

# ============================================================================
# PANEL 1: GRID OF HIPPOCAMPAL TRACES ONLY
# ============================================================================
grid_nrows = int(np.ceil(n_examples / grid_ncols))
fig1 = plt.figure(figsize=(6 * grid_ncols, 2.5 * grid_nrows))
gs = gridspec.GridSpec(grid_nrows, grid_ncols, hspace=0.5, wspace=0.2)

for i in range(n_examples):
    start_sec, end_sec = seizures[i]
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
    ax.set_title(f'Seizure #{i} ({start_sec:.1f}\u2013{end_sec:.1f} s)', fontsize=9, loc='left')
    ax.set_xlabel('Time rel. onset (s)', fontsize=8)
    ax.set_ylabel('LFP (\u00b5V)', fontsize=8)
    ax.tick_params(labelsize=7)

fig1.suptitle('Hippocampal traces \u2014 class 1 seizures (pick your favorites)', y=1.0)
#fig1.savefig(save_path_traces, dpi=300, bbox_inches='tight', transparent=True)
print(f"Saved trace grid to {save_path_traces}")
plt.show()

# ============================================================================
# PANEL 2: AVERAGED PSD ACROSS ALL CLASS-1 SEIZURES
# ============================================================================
psd_list = []
freqs_ref = None

for start_sec, end_sec in seizures:
    if psd_window_sec is None:
        i0 = int(round(start_sec * fs))
        i1 = int(round(end_sec * fs))
    else:
        i0 = int(round(start_sec * fs))
        i1 = int(round((start_sec + psd_window_sec) * fs))
    i1 = min(i1, len(hpc_lfp))
    if i1 - i0 < fs:  # skip anything too short for a stable estimate
        continue

    seg = hpc_lfp[i0:i1]
    seg = clean_trace(seg, fs)

    nperseg = min(len(seg), 2 * fs)  # 2-second windows, or shorter seizures use full length
    f, pxx = welch(seg, fs=fs, nperseg=nperseg)

    if freqs_ref is None:
        freqs_ref = f
    # interpolate onto common freq axis in case nperseg varied across seizures
    pxx_interp = np.interp(freqs_ref, f, pxx)
    psd_list.append(pxx_interp)

psd_arr = np.array(psd_list)
psd_mean = psd_arr.mean(axis=0)
psd_sem = psd_arr.std(axis=0) / np.sqrt(psd_arr.shape[0])

fmask = (freqs_ref >= psd_fmin) & (freqs_ref <= psd_fmax)

fig2, ax_psd = plt.subplots(figsize=(6, 4))
ax_psd.plot(freqs_ref[fmask], psd_mean[fmask], color='k', linewidth=1.2)
ax_psd.fill_between(freqs_ref[fmask], (psd_mean - psd_sem)[fmask], (psd_mean + psd_sem)[fmask],
                     color='k', alpha=0.2)
ax_psd.set_xlabel('Frequency (Hz)')
ax_psd.set_ylabel('Power (\u00b5V\u00b2/Hz)')
ax_psd.set_title(f'Average hippocampal PSD during seizures (n={psd_arr.shape[0]})')
#fig2.savefig(save_path_psd, dpi=300, bbox_inches='tight', transparent=True)
print(f"Saved averaged PSD to {save_path_psd}")
plt.show()

# ============================================================================
# PANEL 3: NON-ICTAL, NON-MOVEMENT CONTROL PSD
# ============================================================================
animal = 'E023'
movement_path = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/movement.npy'
movement_bin_width = 0.1   # seconds per bin
speed_thresh = 1.0         # cm/s -- below this counts as "not moving"
seizure_buffer_sec = 30    # exclude this many seconds before/after every seizure
n_control_windows = len(psd_list)  # match n of seizure PSDs used above
control_window_sec = 5      # length of each control window
rng_seed = 0

movement = np.load(movement_path, allow_pickle=True)
n_move_bins = len(movement)
recording_dur_sec = n_move_bins * movement_bin_width

# build a per-second "available" mask over the whole recording
n_sec = int(recording_dur_sec)
available = np.ones(n_sec, dtype=bool)

# exclude seizure periods (+ buffer), using ALL seizures regardless of class
all_seizures = list(zip(seizure_data['start_sec'], seizure_data['end_sec']))
for s, e in all_seizures:
    lo = max(0, int(s - seizure_buffer_sec))
    hi = min(n_sec, int(e + seizure_buffer_sec) + 1)
    available[lo:hi] = False

# exclude any second that contains movement above threshold
bins_per_sec = int(round(1 / movement_bin_width))
for sec in range(n_sec):
    b0 = sec * bins_per_sec
    b1 = min(b0 + bins_per_sec, n_move_bins)
    if b1 <= b0:
        available[sec] = False
        continue
    if np.any(movement[b0:b1] > speed_thresh):
        available[sec] = False

# also make sure the recording bounds allow a full control_window_sec starting there
available[n_sec - control_window_sec:] = False

candidate_starts = np.flatnonzero(available)
if len(candidate_starts) < n_control_windows:
    print(f"WARNING: only {len(candidate_starts)} valid non-ictal/non-movement "
          f"{control_window_sec}s windows available; requested {n_control_windows}")

rng = np.random.default_rng(rng_seed)
chosen_starts = rng.choice(candidate_starts, size=min(n_control_windows, len(candidate_starts)),
                            replace=False)

control_psd_list = []
for start_sec in chosen_starts:
    i0 = int(round(start_sec * fs))
    i1 = int(round((start_sec + control_window_sec) * fs))
    i1 = min(i1, len(hpc_lfp))
    seg = hpc_lfp[i0:i1]
    seg = clean_trace(seg, fs)
    nperseg = min(len(seg), 2 * fs)
    f, pxx = welch(seg, fs=fs, nperseg=nperseg)
    pxx_interp = np.interp(freqs_ref, f, pxx)
    control_psd_list.append(pxx_interp)

control_arr = np.array(control_psd_list)
control_mean = control_arr.mean(axis=0)
control_sem = control_arr.std(axis=0) / np.sqrt(control_arr.shape[0])

fig3, ax_ctrl = plt.subplots(figsize=(6, 4))
ax_ctrl.plot(freqs_ref[fmask], psd_mean[fmask], color='red', linewidth=1.2, label='Seizure')
ax_ctrl.fill_between(freqs_ref[fmask], (psd_mean - psd_sem)[fmask], (psd_mean + psd_sem)[fmask],
                      color='red', alpha=0.15)
ax_ctrl.plot(freqs_ref[fmask], control_mean[fmask], color='k', linewidth=1.2, label='Non-ictal, still')
ax_ctrl.fill_between(freqs_ref[fmask], (control_mean - control_sem)[fmask], (control_mean + control_sem)[fmask],
                      color='k', alpha=0.15)
ax_ctrl.set_xlabel('Frequency (Hz)')
ax_ctrl.set_ylabel('Power (\u00b5V\u00b2/Hz)')
ax_ctrl.set_title(f'Seizure vs. control PSD (n={psd_arr.shape[0]} vs n={control_arr.shape[0]})')
ax_ctrl.legend(frameon=False)
save_path_psd_ctrl = '/media/ben4X/(E)HPC_Acute/Figures/E075_seizure_vs_control_psd.svg'
#fig3.savefig(save_path_psd_ctrl, dpi=300, bbox_inches='tight', transparent=True)
print(f"Saved seizure-vs-control PSD to {save_path_psd_ctrl}")
plt.show()

# ============================================================================
# PANEL 4: 3 SELECTED SEIZURES, CORTICAL + HIPPOCAMPAL TRACES
# ============================================================================
# NOTE: hip_ch above (300) was only used to pull the single hpc_lfp trace for
# panels 1-3. Here we explicitly pull BOTH channels from the raw memmap so the
# labeling can't get confused.
cortical_ch = 300
hippocampal_ch = 130

seizure_indices = [5, 6, 7]  # <-- pick your three favorite seizure indices from Panel 1's grid

ctx_lfp_full = np.array(lfp[:, cortical_ch]) * bits_to_volts * 1e6
hpc_lfp_full = np.array(lfp[:, hippocampal_ch]) * bits_to_volts * 1e6

save_path_selected_traces = '/media/ben4X/(E)HPC_Acute/Figures/E078_selected_seizures_ctx_hpc.svg'

fig4 = plt.figure(figsize=(10, 3 * len(seizure_indices)))
gs4 = gridspec.GridSpec(len(seizure_indices), 2, hspace=0.5, wspace=0.25)

for row, idx in enumerate(seizure_indices):
    start_sec, end_sec = seizures[idx]
    win_start = max(0, start_sec - pad_sec)
    win_end = end_sec + pad_sec
    i0 = int(round(win_start * fs))
    i1 = min(int(round(win_end * fs)), len(hpc_lfp_full))

    t = np.arange(i1 - i0) / fs + win_start - start_sec

    for col, (chan_lfp, label, color) in enumerate([
        (ctx_lfp_full, f'Cortical (ch {cortical_ch})', 'tab:blue'),
        (hpc_lfp_full, f'Hippocampal (ch {hippocampal_ch})', 'tab:green'),
    ]):
        seg = clean_trace(chan_lfp[i0:i1], fs)
        seg = bandpass(seg, 1, 50, fs) 
        ax = fig4.add_subplot(gs4[row, col])
        ax.plot(t, seg, color=color, linewidth=0.6)
        ax.axvspan(0, end_sec - start_sec, color='red', alpha=0.08)
        ax.set_title(f'Seizure #{idx} \u2014 {label} ({start_sec:.1f}\u2013{end_sec:.1f} s)',
                     fontsize=9, loc='left')
        ax.set_xlabel('Time rel. onset (s)', fontsize=8)
        ax.set_ylabel('LFP (\u00b5V)', fontsize=8)
        ax.tick_params(labelsize=7)

fig4.suptitle('Selected seizures \u2014 cortical vs. hippocampal traces', y=1.0)
fig4.savefig(save_path_selected_traces, dpi=300, bbox_inches='tight', transparent=True)
print(f"Saved selected-seizure trace figure to {save_path_selected_traces}")
plt.show()

# ============================================================================
# PANEL 5 & 6: SEIZURE VS. CONTROL PSD, SEPARATELY FOR CORTEX AND HIPPOCAMPUS
# ============================================================================
def seizure_psds(chan_lfp, seizures, fs, freqs_ref, psd_window_sec):
    out = []
    for start_sec, end_sec in seizures:
        if psd_window_sec is None:
            i0 = int(round(start_sec * fs))
            i1 = int(round(end_sec * fs))
        else:
            i0 = int(round(start_sec * fs))
            i1 = int(round((start_sec + psd_window_sec) * fs))
        i1 = min(i1, len(chan_lfp))
        if i1 - i0 < fs:
            continue
        seg = clean_trace(chan_lfp[i0:i1], fs)
        nperseg = min(len(seg), 2 * fs)
        f, pxx = welch(seg, fs=fs, nperseg=nperseg)
        if freqs_ref is None:
            freqs_ref = f
        out.append(np.interp(freqs_ref, f, pxx))
    return np.array(out), freqs_ref

def control_psds(chan_lfp, chosen_starts, fs, freqs_ref, control_window_sec):
    out = []
    for start_sec in chosen_starts:
        i0 = int(round(start_sec * fs))
        i1 = int(round((start_sec + control_window_sec) * fs))
        i1 = min(i1, len(chan_lfp))
        seg = clean_trace(chan_lfp[i0:i1], fs)
        nperseg = min(len(seg), 2 * fs)
        f, pxx = welch(seg, fs=fs, nperseg=nperseg)
        out.append(np.interp(freqs_ref, f, pxx))
    return np.array(out)

def plot_seizure_vs_control(seiz_arr, ctrl_arr, freqs_ref, fmask, title, save_path):
    seiz_mean = seiz_arr.mean(axis=0)
    seiz_sem = seiz_arr.std(axis=0) / np.sqrt(seiz_arr.shape[0])
    ctrl_mean = ctrl_arr.mean(axis=0)
    ctrl_sem = ctrl_arr.std(axis=0) / np.sqrt(ctrl_arr.shape[0])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(freqs_ref[fmask], seiz_mean[fmask], color='red', linewidth=1.2, label='Seizure')
    ax.fill_between(freqs_ref[fmask], (seiz_mean - seiz_sem)[fmask], (seiz_mean + seiz_sem)[fmask],
                     color='red', alpha=0.15)
    ax.plot(freqs_ref[fmask], ctrl_mean[fmask], color='k', linewidth=1.2, label='Non-ictal, still')
    ax.fill_between(freqs_ref[fmask], (ctrl_mean - ctrl_sem)[fmask], (ctrl_mean + ctrl_sem)[fmask],
                     color='k', alpha=0.15)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Power (\u00b5V\u00b2/Hz)')
    ax.set_title(f'{title} (n={seiz_arr.shape[0]} vs n={ctrl_arr.shape[0]})')
    ax.legend(frameon=False)
    #fig.savefig(save_path, dpi=300, bbox_inches='tight', transparent=True)
    print(f"Saved {title} to {save_path}")
    plt.show()

# cortical
ctx_seiz_arr, _ = seizure_psds(ctx_lfp_full, seizures, fs, freqs_ref, psd_window_sec)
ctx_ctrl_arr = control_psds(ctx_lfp_full, chosen_starts, fs, freqs_ref, control_window_sec)
plot_seizure_vs_control(
    ctx_seiz_arr, ctx_ctrl_arr, freqs_ref, fmask,
    title=f'Cortical (ch {cortical_ch}) seizure vs. control PSD',
    save_path='/media/ben4X/(E)HPC_Acute/Figures/E023_cortical_seizure_vs_control_psd.svg',
)

# hippocampal (reusing the seizures/control windows already computed above for consistency
# with Panels 2-3, just re-run on the explicitly-named hippocampal_ch trace)
hpc_seiz_arr, _ = seizure_psds(hpc_lfp_full, seizures, fs, freqs_ref, psd_window_sec)
hpc_ctrl_arr = control_psds(hpc_lfp_full, chosen_starts, fs, freqs_ref, control_window_sec)
plot_seizure_vs_control(
    hpc_seiz_arr, hpc_ctrl_arr, freqs_ref, fmask,
    title=f'Hippocampal (ch {hippocampal_ch}) seizure vs. control PSD',
    save_path='/media/ben4X/(E)HPC_Acute/Figures/E023/cortical_seizure_example.svg',
)