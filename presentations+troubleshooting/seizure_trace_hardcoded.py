import numpy as np
import os
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt

# ============================================================================
# EDIT THESE PATHS / PARAMETERS
# ============================================================================
npx_lfp = '/media/ben4X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
seizure_times = '/media/ben4X/(E)HPC_Acute/Processed/E023/seizures.npy'
ch = 300
fs = 1000
seizure_idx = 5

wide_buffer = 10          # s of context on either side
band = (1, 50)            # presentation filter (Hz)

save_path = '/media/ben4X/(E)HPC_Acute/Figures/E023/seizure_zoomed_out.svg'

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
# PULL ONLY THE WINDOW WE NEED (+ padding for filter edges)
# ============================================================================
edge_pad = 3.0
w0 = max(0.0, start_sec - wide_buffer - edge_pad)
w1 = end_sec + wide_buffer + edge_pad
i0 = int(round(w0 * fs))
i1 = min(int(round(w1 * fs)), n_samples)

raw = np.array(lfp[i0:i1, ch]) * bits_to_volts * 1e6   # microvolts
t_abs = np.arange(len(raw)) / fs + i0 / fs
t_rel = t_abs - start_sec

sos = butter(4, band, btype='band', output='sos', fs=fs)
filt = sosfiltfilt(sos, raw)

def crop(t, x, lo, hi):
    m = (t >= lo) & (t <= hi)
    return t[m], x[m]

# ============================================================================
# FIGURE (middle panel only)
# ============================================================================
fig, ax = plt.subplots(figsize=(9, 2.6))

lo, hi = -wide_buffer, dur + wide_buffer
tt, xx = crop(t_rel, filt, lo, hi)
ax.plot(tt, xx, color='k', linewidth=0.5)
ax.axvspan(0, dur, color='red', alpha=0.08)
ax.set_xlim(lo, hi)
ax.set_ylabel('LFP (\u00b5V)')
ax.set_xlabel('Time rel. onset (s)')
ax.set_title('Zoomed out', loc='left', fontsize=10)

fig.savefig(save_path, bbox_inches='tight', transparent=True)
print(f"Figure path: {save_path}")
plt.show()