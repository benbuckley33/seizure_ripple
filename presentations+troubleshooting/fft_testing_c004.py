#Testing in first SW-Ripple experiment to see if the LFP looked good, which it didn't. 
import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
import pyabf

# Load data
#mat = scipy.io.loadmat('/media/ben3X/(C)LFP_Ripples/Processed/output.mat')
#channel_names = [k for k in mat.keys() if not k.startswith('_')]
#hpc_data = mat[channel_names[13]].squeeze()

abf = pyabf.ABF('/media/ben3X/(C)LFP_Ripples/2026_03_06_STG_STG_CL_RED_CL_bilateral_100uA_100Hz_0002.abf')
abf.setSweep(sweepNumber=0, channel=1)
hpc_data = abf.sweepY
fs = abf.dataRate



#fs = 2000

# Compute power spectrum using Welch's method
freqs, psd = welch(hpc_data, fs=fs, nperseg=4*fs)  # 4 second windows

# Plot
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# Linear scale
axes[0].plot(freqs, psd, 'b', linewidth=0.8)
axes[0].set_xlabel('Frequency (Hz)')
axes[0].set_ylabel('Power')
axes[0].set_title('Power Spectrum (linear)')
axes[0].set_xlim(0, 300)

# Log scale (more useful — shows low and high freq structure together)
axes[1].semilogy(freqs, psd, 'b', linewidth=0.8)
axes[1].set_xlabel('Frequency (Hz)')
axes[1].set_ylabel('Power (log)')
axes[1].set_title('Power Spectrum (log scale)')
axes[1].set_xlim(0, 300)

# Mark frequency bands of interest
for ax in axes:
    ax.axvspan(4, 8, alpha=0.2, color='purple', label='Theta (4-8Hz)')
    ax.axvspan(100, 250, alpha=0.2, color='red', label='Ripple (100-250Hz)')
    ax.axvspan(30, 80, alpha=0.2, color='green', label='Gamma (30-80Hz)')
    ax.legend()

plt.tight_layout()
plt.savefig('power_spectrum.png', dpi=150)
plt.show()