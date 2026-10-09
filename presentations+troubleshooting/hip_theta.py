import numpy as np
import os
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================================
# EDIT THESE PATHS / PARAMETERS
# ============================================================================
animal = 'E023'
base = '/media/ben4X/(E)HPC_Acute'
npx_lfp = f'{base}/Processed/{animal}/{animal}_lfp.npy'
seizure_times = f'{base}/Processed/{animal}/seizures.npy'
movement_path = f'{base}/Processed/{animal}/movement.npy'
hip_ch = 160
fs = 1000

movement_bin_width = 0.1   # seconds per movement bin
min_move_sec = 1.0         # run must last at least this long (sustained)
run_thresh = 5.0           # cm/s -- every bin in a "run" window must exceed this
still_thresh = 1.0         # cm/s -- every bin in a "still" window must be below this
seizure_buffer_sec = 30    # exclude this many seconds around every seizure
pad_sec = 1                # context before/after each example run in the trace grid

n_examples = 6             # candidate fastest-running windows to plot
grid_ncols = 2
theta_band = (4, 12)       # Hz, for the filtered overlay + shaded band on PSD

psd_window_sec = 2         # window length for PSD (both running and control)
psd_fmin = 0.5
psd_fmax = 20
rng_seed = 0

save_figs = False
save_traces = f'{base}/Figures/{animal}_theta_trace_grid.svg'
save_psd = f'{base}/Figures/{animal}_theta_vs_still_psd.svg'

# ============================================================================
# LOAD HIPPOCAMPAL LFP -> MICROVOLTS
# ============================================================================
file_size = os.path.getsize(npx_lfp)
n_samples = file_size // (384 * 4)
lfp = np.memmap(npx_lfp, dtype='float32', mode='r', shape=(n_samples, 384))
hpc_lfp = np.array(lfp[:, hip_ch])

Vmax = 0.62
Imax = 8192
gain = 80
bits_to_volts = Vmax / Imax / gain
hpc_lfp = hpc_lfp * bits_to_volts * 1e6

# ============================================================================
# FILTERS
# ============================================================================
def lowpass(sig, cutoff, fs, order=4):
    sos = butter(order, cutoff, btype='low', output='sos', fs=fs)
    return sosfiltfilt(sos, sig)

def bandpass(sig, lo, hi, fs, order=4):
    sos = butter(order, [lo, hi], btype='band', output='sos', fs=fs)
    return sosfiltfilt(sos, sig)

def clean_trace(seg, fs):
    seg = lowpass(seg, cutoff=100, fs=fs)
    b, a = iirnotch(60, 30, fs)
    return filtfilt(b, a, seg)

# ============================================================================
# MOVEMENT + EXCLUSION MASKS (all in movement-bin units)
# ============================================================================
movement = np.load(movement_path, allow_pickle=True).astype(float)
n_bins = len(movement)
bins_per_sec = int(round(1 / movement_bin_width))
bw = movement_bin_width

# bins near ANY seizure (all classes) are unusable
seizure_data = np.load(seizure_times, allow_pickle=True).item()
bad = np.zeros(n_bins, dtype=bool)
for s, e in zip(seizure_data['start_sec'], seizure_data['end_sec']):
    lo = max(0, int((s - seizure_buffer_sec) / bw))
    hi = min(n_bins, int((e + seizure_buffer_sec) / bw) + 1)
    bad[lo:hi] = True

# also don't run past the end of the LFP
max_bin = int(n_samples / fs / bw)
bad[max_bin:] = True

def window_all(cond, win_bins):
    """True at index i if cond is True for all bins in [i, i+win_bins)."""
    c = np.concatenate([[0], np.cumsum(cond.astype(int))])
    n_valid = len(cond) - win_bins + 1
    return (c[win_bins:win_bins + n_valid] - c[:n_valid]) == win_bins

# ============================================================================
# FIND FASTEST SUSTAINED RUNNING WINDOWS
# ============================================================================
move_win = int(round(min_move_sec / bw))
sustained = window_all((movement > run_thresh) & ~bad, move_win)

csum = np.concatenate([[0], np.cumsum(movement)])
roll_mean = (csum[move_win:] - csum[:-move_win]) / move_win
score = np.where(sustained, roll_mean[:len(sustained)], -np.inf)

# greedy pick of the top non-overlapping windows
order = np.argsort(score)[::-1]
picked = []
for idx in order:
    if not np.isfinite(score[idx]) or len(picked) >= n_examples:
        break
    if all(abs(idx - p) >= move_win + 2 * int(pad_sec / bw) for p in picked):
        picked.append(idx)

if len(picked) == 0:
    raise RuntimeError(f"No windows with speed > {run_thresh} cm/s for {min_move_sec}s found. Lower run_thresh.")

run_windows = [(i * bw, i * bw + min_move_sec, score[i]) for i in picked]
print(f"Found {len(run_windows)} fastest sustained running windows:")
for k, (s, e, sp) in enumerate(run_windows):
    print(f"  #{k}: {s:.1f}-{e:.1f} s, mean speed {sp:.1f} cm/s")

# ============================================================================
# PANEL 1: TRACE GRID (theta-filtered overlay + speed underneath)
# ============================================================================
n_ex = len(run_windows)
grid_nrows = int(np.ceil(n_ex / grid_ncols))
fig1 = plt.figure(figsize=(6 * grid_ncols, 3.2 * grid_nrows))
outer = gridspec.GridSpec(grid_nrows, grid_ncols, hspace=0.55, wspace=0.25)

for i, (start_sec, end_sec, sp) in enumerate(run_windows):
    win_start = max(0, start_sec - pad_sec)
    win_end = end_sec + pad_sec
    i0 = int(round(win_start * fs))
    i1 = min(int(round(win_end * fs)), len(hpc_lfp))

    seg = clean_trace(hpc_lfp[i0:i1], fs)
    seg_theta = bandpass(hpc_lfp[i0:i1], *theta_band, fs)
    t = np.arange(len(seg)) / fs + win_start - start_sec

    inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[i // grid_ncols, i % grid_ncols],
                                             height_ratios=[3, 1], hspace=0.1)
    ax = fig1.add_subplot(inner[0])
    ax.plot(t, seg, color='k', linewidth=0.6, label='Broadband')
    #ax.plot(t, seg_theta, color='tab:green', linewidth=0.8, alpha=0.8, label=f'{theta_band[0]}-{theta_band[1]} Hz')
    ax.axvspan(0, end_sec - start_sec, color='green', alpha=0.08)
    ax.set_title(f'Run #{i} ({start_sec:.1f}\u2013{end_sec:.1f} s, {sp:.1f} cm/s)', fontsize=9, loc='left')
    ax.set_ylabel('LFP (\u00b5V)', fontsize=8)
    ax.tick_params(labelsize=7, labelbottom=False)
    if i == 0:
        ax.legend(frameon=False, fontsize=7, loc='upper right')

    ax_sp = fig1.add_subplot(inner[1], sharex=ax)
    b0 = int(win_start / bw)
    b1 = min(int(win_end / bw), n_bins)
    t_sp = np.arange(b0, b1) * bw - start_sec
    ax_sp.plot(t_sp, movement[b0:b1], color='tab:orange', linewidth=0.8)
    ax_sp.set_xlabel('Time rel. run start (s)', fontsize=8)
    ax_sp.set_ylabel('cm/s', fontsize=8)
    ax_sp.tick_params(labelsize=7)

fig1.suptitle('Hippocampal traces \u2014 fastest sustained running (theta)', y=1.0)
if save_figs:
    fig1.savefig(save_traces, dpi=300, bbox_inches='tight', transparent=True)
plt.show()

# ============================================================================
# PANEL 2: THETA (RUNNING) vs STILL CONTROL PSD
# ============================================================================
psd_win_bins = int(round(psd_window_sec / bw))
run_ok = window_all((movement > run_thresh) & ~bad, psd_win_bins)
still_ok = window_all((movement < still_thresh) & ~bad, psd_win_bins)

# non-overlapping grid of candidate window starts (in bins)
grid_starts = np.arange(0, len(run_ok), psd_win_bins)
run_starts = grid_starts[run_ok[grid_starts]]
still_starts = grid_starts[still_ok[grid_starts[grid_starts < len(still_ok)]]] if len(still_ok) else np.array([])

print(f"{len(run_starts)} running windows, {len(still_starts)} still windows ({psd_window_sec}s each)")

rng = np.random.default_rng(rng_seed)
n_use = min(len(run_starts), len(still_starts))
if n_use == 0:
    raise RuntimeError("No valid running or still windows. Relax run_thresh / still_thresh.")
run_choice = np.sort(rng.choice(run_starts, size=n_use, replace=False))
still_choice = np.sort(rng.choice(still_starts, size=n_use, replace=False))

def window_psds(starts):
    out, f_ref = [], None
    for b in starts:
        i0 = int(round(b * bw * fs))
        i1 = i0 + int(psd_window_sec * fs)
        if i1 > len(hpc_lfp):
            continue
        seg = clean_trace(hpc_lfp[i0:i1], fs)
        f, pxx = welch(seg, fs=fs, nperseg=min(len(seg), 2 * fs))
        if f_ref is None:
            f_ref = f
        out.append(np.interp(f_ref, f, pxx))
    return np.array(out), f_ref

run_arr, freqs_ref = window_psds(run_choice)
still_arr, _ = window_psds(still_choice)

fmask = (freqs_ref >= psd_fmin) & (freqs_ref <= psd_fmax)

def mean_sem(arr):
    return arr.mean(axis=0), arr.std(axis=0) / np.sqrt(arr.shape[0])

run_mean, run_sem = mean_sem(run_arr)
still_mean, still_sem = mean_sem(still_arr)

fig2, ax2 = plt.subplots(figsize=(6, 4))
ax2.axvspan(*theta_band, color='green', alpha=0.06)
ax2.plot(freqs_ref[fmask], run_mean[fmask], color='tab:green', linewidth=1.2, label='Running (theta)')
ax2.fill_between(freqs_ref[fmask], (run_mean - run_sem)[fmask], (run_mean + run_sem)[fmask],
                 color='tab:green', alpha=0.15)
ax2.plot(freqs_ref[fmask], still_mean[fmask], color='k', linewidth=1.2, label='Still')
ax2.fill_between(freqs_ref[fmask], (still_mean - still_sem)[fmask], (still_mean + still_sem)[fmask],
                 color='k', alpha=0.15)
ax2.set_xlabel('Frequency (Hz)')
ax2.set_ylabel('Power (\u00b5V\u00b2/Hz)')
ax2.set_title(f'Running vs. still PSD (n={run_arr.shape[0]} vs n={still_arr.shape[0]})')
ax2.legend(frameon=False)
if save_figs:
    fig2.savefig(save_psd, dpi=300, bbox_inches='tight', transparent=True)
plt.show()