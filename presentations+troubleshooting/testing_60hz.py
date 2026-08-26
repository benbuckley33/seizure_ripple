from scipy.signal import welch
import matplotlib.pyplot as plt
import os
import numpy as np

data = '/media/ben3X/(E)HPC_Acute/Processed/E075/lfp_short.npy'
n_channels = 384
some_hip_channel = 95
fs = 1000


file_size = os.path.getsize(data)
print(file_size % (n_channels * 4))
n_samples = file_size // (n_channels * 4)
lfp = np.memmap(data, dtype = 'float32', mode = 'r', shape = (n_samples, n_channels))

# --- new: pick a time window and plot the raw trace ---
start_sec = 347          # start 10s in, so you're past any edge effects
duration_sec = 3        # 8 seconds of trace
start_samp = int(start_sec * fs)
end_samp = int((start_sec + duration_sec) * fs)

trace = lfp[start_samp:end_samp, some_hip_channel]
t = np.arange(len(trace)) / fs + start_sec

plt.figure(figsize=(14, 4))
plt.plot(t, trace)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.title(f'Channel {some_hip_channel}, {start_sec}-{start_sec+duration_sec}s')
plt.show()





f, Pxx = welch(lfp[:, some_hip_channel], fs=1000, nperseg=4096)
plt.semilogy(f, Pxx)
plt.xlim(0, 300)
plt.axvline(60, color='r', ls='--')
plt.axvline(120, color='r', ls='--')
plt.show()