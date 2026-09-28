import numpy as np
import scipy.signal 

import os
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import pandas as pd
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.npx_to_volts import npx_to_volts


files = { 'E023': ['/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin', [100,170]],
         'E075': ['/media/ben3X/(E)HPC_Acute/Raw/E075/E075_real_g0/E075_real_g0_imec0/E075_real_g0_t0.imec0.ap.bin', [130, 200]],
         'E078': ['/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_imec0/E078_g0_t0.imec0.ap.bin', [100,170]]}
animal_ids = ['E023', 'E075', 'E078']

total_channels = 385
padding = 20
fs = 30000
window_sec = 1
window = int(window_sec*fs)
bits_to_uv = .62 /8192 /80 * 1e6

def interp_line_noise(f, Pxx, line_freqs=(60, 120, 180, 220, 240, 300, 330, 360, 420, 440, 480), halfwidth=1.5):
    """Linearly interpolate across line-noise bins in a Welch PSD (axis=0 is freq)."""
    Pxx = Pxx.copy()
    for lf in line_freqs:
        mask = (f >= lf - halfwidth) & (f <= lf + halfwidth)
        lo, hi = np.where(mask)[0][[0, -1]]
        # interpolate in log-power space across the notch region
        Pxx[lo:hi+1] = np.exp(np.linspace(
            np.log(Pxx[max(lo-1,0)]), np.log(Pxx[min(hi+1, len(f)-1)]),
            hi - lo + 1
        ))
    return Pxx

all_traces = []
r_dict = {}
preictal = []
postictal = []
for animal in animal_ids:
    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True).item()
    mask1 = np.isin(seizure_file['class'], [1])
    seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    file_size = os.path.getsize(files[animal][0])
    rows = (file_size // 2) // total_channels
    data = np.memmap(files[animal][0], dtype='int16', mode='r', shape=(rows, total_channels))
    data = data[:, files[animal][1][0]:files[animal][1][1]]
    for i, (start, end) in enumerate(seizures):
        seizure_id = f'{animal}_{i}'
        r_dict[seizure_id] = {'animal': animal, 'seizure_idx': i}
        sample = int(start * fs)
        filt_pad = int((2 + padding) * fs)
        filt_start = sample - filt_pad
        filt_end = sample + (3 * filt_pad)
        filt_window = data[filt_start:filt_end, :].astype(np.float64)
        sos = signal.butter(4, [0.5, 500], btype='bandpass', fs=fs, output='sos')
        filtered_lfp = signal.sosfiltfilt(sos, filt_window, axis=0)

        filtered_lfp = np.array(filtered_lfp)
        rel_sample = sample - filt_start
        pre = rel_sample - (3 * fs)
        ictal = rel_sample + (3 * fs)
        f, Pxx = signal.welch(filtered_lfp[pre:rel_sample,:], fs, nperseg=window, axis=0)
        Pxx = interp_line_noise(f, Pxx) * bits_to_uv**2
        preictal.append((f, Pxx))
        f2, Pxx2 = signal.welch(filtered_lfp[rel_sample:ictal,:], fs, nperseg=window, axis=0)
        Pxx2 = interp_line_noise(f2, Pxx2) * bits_to_uv**2
        postictal.append((f2, Pxx2))

pre_pxx = np.stack([p.mean(axis=1) for f, p in preictal])   
post_pxx = np.stack([p.mean(axis=1) for f, p in postictal])


pre_mean = pre_pxx.mean(axis=0)
pre_sem = pre_pxx.std(axis=0) / np.sqrt(pre_pxx.shape[0])
post_mean = post_pxx.mean(axis=0)
post_sem = post_pxx.std(axis=0) / np.sqrt(post_pxx.shape[0])

f = preictal[0][0]  
mask = (f>=0.5) & (f <= 500)


fig, ax = plt.subplots()
ax.plot(f[mask], pre_mean[mask], label='preictal', color = 'black')
ax.fill_between(f[mask], (pre_mean - pre_sem)[mask], (pre_mean + pre_sem)[mask], alpha=0.3, color = 'black')
ax.plot(f[mask], post_mean[mask], label='Ictal', color = 'red')
ax.fill_between(f[mask], (post_mean - post_sem)[mask], (post_mean + post_sem)[mask], alpha=0.3, color = 'red')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel(r'Power ($\mu V^2$/Hz)')
ax.legend()
plt.show()
fig.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/peri_ictal_psd.svg')