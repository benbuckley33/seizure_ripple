
import numpy as np
import os
from scipy.signal import butter, sosfiltfilt, spectrogram
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================================
# EDIT THESE PATHS / PARAMETERS
# ============================================================================
npx_lfp = '/media/ben4X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
seizure_times = '/media/ben4X/(E)HPC_Acute/Processed/E023/seizures.npy'
ch = 300
fs = 1000
seizure_idx = 5            # index into the class-1 seizure list (same indexing as your grid)

zoom_buffer = 0.2          # s of context around seizure in the zoomed-in trace
wide_buffer = 10          # s of context on either side in the zoomed-out trace + spectrogram

band = (1, 50)             # presentation filter for traces only (Hz)
spec_fmax = 50             # spectrogram y-limit (Hz)
spec_win = 1.0             # spectrogram window length (s)
spec_overlap = 0.9         # fractional overlap

save_path = '/media/ben4X/(E)HPC_Acute/Figures/E023/seizure_spectrogram.svg'

# ============================================================================
# LOAD
# ============================================================================
file_size = os.path.getsize(npx_lfp)
n_samples = file_size // (384 * 4)
lfp = np.memmap(npx_lfp, dtype='float32', mode='r', shape=(n_samples, 384))

Vmax, Imax, gain = 0.62, 8192, 80
bits_to_volts = Vmax / Imax / gain

seizure_data = np.load(seizure_times, allow_pickle=True).item()
class_mask = np.isin(seizure_data['class'], [1])
seizures = list(zip(seizure_data['start_sec'][class_mask],
                    seizure_data['end_sec'][class_mask]))
start_sec, end_sec = seizures[seizure_idx]
dur = end_sec - start_sec
print(f"Seizure #{seizure_idx}: {start_sec:.2f}-{end_sec:.2f} s ({dur:.2f} s)")

# ============================================================================
# PULL ONLY THE WINDOW WE NEED (+ padding so filter edges can be cropped off)
# ============================================================================
edge_pad = 3.0  # extra seconds on each side, used only to avoid filter edge artifacts
w0 = max(0.0, start_sec - wide_buffer - edge_pad)
w1 = end_sec + wide_buffer + edge_pad
i0 = int(round(w0 * fs))
i1 = min(int(round(w1 * fs)), n_samples)

raw = np.array(lfp[i0:i1, ch]) * bits_to_volts * 1e6   # microvolts, unfiltered
t_abs = np.arange(len(raw)) / fs + i0 / fs
t_rel = t_abs - start_sec                                # time relative to seizure onset

# presentation-only bandpass (1-50 Hz)
sos = butter(4, band, btype='band', output='sos', fs=fs)
filt = sosfiltfilt(sos, raw)

def crop(t, x, lo, hi):
    m = (t >= lo) & (t <= hi)
    return t[m], x[m]

# ============================================================================
# SPECTROGRAM (on unfiltered data, so the display band doesn't shape it)
# ============================================================================
nperseg = int(spec_win * fs)
noverlap = int(spec_overlap * nperseg)
f, t_spec, Sxx = spectrogram(raw, fs=fs, nperseg=nperseg, noverlap=noverlap,
                             window='hann', scaling='density')
t_spec_rel = t_spec + i0 / fs - start_sec
fm = f <= spec_fmax
Sdb = 10 * np.log10(Sxx[fm] + 1e-12)

# ============================================================================
# FIGURE
# ============================================================================
fig = plt.figure(figsize=(9, 8))
gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 1.2], width_ratios=[40, 1],
                       hspace=0.45, wspace=0.03)

# --- Row 1: zoomed in (seizure + 200 ms) ---
ax1 = fig.add_subplot(gs[0, 0])
lo, hi = -zoom_buffer, dur + zoom_buffer
tt, xx = crop(t_rel, filt, lo, hi)
ax1.plot(tt, xx, color='k', linewidth=0.7)
ax1.axvspan(0, dur, color='red', alpha=0.08)
ax1.set_xlim(lo, hi)
ax1.set_ylabel('LFP (\u00b5V)')
ax1.set_xlabel('Time rel. onset (s)')
ax1.set_title(f'Zoomed in (ch {ch}, {band[0]}\u2013{band[1]} Hz)', loc='left', fontsize=10)

# --- Row 2: zoomed out (+/- 6.5 s) ---
ax2 = fig.add_subplot(gs[1, 0])
lo2, hi2 = -wide_buffer, dur + wide_buffer
tt, xx = crop(t_rel, filt, lo2, hi2)
ax2.plot(tt, xx, color='k', linewidth=0.5)
ax2.axvspan(0, dur, color='red', alpha=0.08)
ax2.set_xlim(lo2, hi2)
ax2.set_ylabel('LFP (\u00b5V)')
ax2.tick_params(labelbottom=False)
ax2.set_title('Zoomed out', loc='left', fontsize=10)

# --- Row 3: spectrogram, same x-range as zoomed-out trace ---
ax3 = fig.add_subplot(gs[2, 0], sharex=ax2)
vmin, vmax = np.percentile(Sdb, [5, 99])
im = ax3.pcolormesh(t_spec_rel, f[fm], Sdb, shading='auto', cmap='viridis',
                    vmin=vmin, vmax=vmax)
ax3.axvline(0, color='w', linestyle='--', linewidth=0.8)
ax3.axvline(dur, color='w', linestyle='--', linewidth=0.8)
ax3.set_ylim(0, spec_fmax)
ax3.set_xlim(lo2, hi2)
ax3.set_ylabel('Frequency (Hz)')
ax3.set_xlabel('Time rel. onset (s)')

cax = fig.add_subplot(gs[2, 1])
cb = fig.colorbar(im, cax=cax)
cb.set_label('Power (dB)', fontsize=8)

fig.savefig(save_path, dpi=300, bbox_inches='tight', transparent=True)
print(f"Figure path: {save_path} (uncomment savefig line to write)")
plt.show()