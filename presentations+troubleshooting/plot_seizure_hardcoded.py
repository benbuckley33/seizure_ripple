#Hardcoded seizure trace for presentation

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.signal import decimate, butter, filtfilt
import pywt

# -------- USER PARAMETERS --------
file_path = "/media/ben3X/(B)Medial_Septum/raw/ms7_gary_g0_t0.obx0.obx.bin"
sampling_rate = 30000
n_channels = 13
channel_index = 2
start_time = 295
end_time = 301
freq_min = 1
freq_max = 50

# -------- LOAD --------
start_sample = int(start_time * sampling_rate)
end_sample = int(end_time * sampling_rate)
data = np.memmap(file_path, dtype='int16', mode='r')
total_samples = data.size // n_channels
data = data[:total_samples * n_channels]
data = data.reshape((total_samples, n_channels))
segment = data[start_sample:end_sample, channel_index].astype(np.float32)
segment = segment - np.mean(segment)

# -------- DOWNSAMPLE TO 1 kHz --------
segment_ds = decimate(segment, 5, ftype='fir', zero_phase=True)
segment_ds = decimate(segment_ds, 6, ftype='fir', zero_phase=True)
fs_ds = sampling_rate // 30
time_ds = np.linspace(start_time, end_time, len(segment_ds))

# -------- BANDPASS 1–50 Hz --------
b, a = butter(4, [freq_min, freq_max - 1], btype='bandpass', fs=fs_ds)
segment_filt = filtfilt(b, a, segment_ds)

# -------- PRINT VOLTAGE SCALE INFO --------
sig_min, sig_max = segment_filt.min(), segment_filt.max()
peak_to_peak = sig_max - sig_min
rms = np.sqrt(np.mean(segment_filt**2))
print("=" * 40)
print("EEG Trace Voltage Scale (raw int16 units)")
print(f"  Min:          {sig_min:.1f}")
print(f"  Max:          {sig_max:.1f}")
print(f"  Peak-to-peak: {peak_to_peak:.1f}")
print(f"  RMS:          {rms:.1f}")
print("(Multiply by your uV/bit conversion factor if known)")
print("=" * 40)

# -------- MORLET WAVELET TRANSFORM --------
freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), num=200)
wavelet = 'cmor1.5-1.0'
centre_freq = pywt.central_frequency(wavelet)
scales = (centre_freq * fs_ds) / freqs
coeffs, _ = pywt.cwt(segment_filt, scales, wavelet, sampling_period=1.0 / fs_ds)
power = np.abs(coeffs) ** 2
power_db = 10 * np.log10(power + 1e-12)
vmin, vmax = np.percentile(power_db, [50, 99])

# -------- PLOT --------
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(14, 6),
    gridspec_kw={'height_ratios': [1, 1.8], 'hspace': 0.04},
    sharex=True
)
fig.patch.set_facecolor('none')
fig.patch.set_alpha(0)

# --- EEG Trace ---
ax1.set_facecolor('none')
ax1.plot(time_ds, segment_filt, color='black', linewidth=0.8)

# REMOVED: ylabel ("Amplitude") and title ("Ch3...")
ax1.set_ylabel("")
ax1.set_title("")

for spine in ax1.spines.values():
    spine.set_visible(False)
# REMOVED: top tick marks by turning off all ticks on ax1
ax1.tick_params(colors='black', labelbottom=False, left=False, labelleft=False,
                bottom=False, top=False)

pad = (sig_max - sig_min) * 0.15
ax1.set_ylim(sig_min - pad, sig_max + pad)

# --- Wavelet Spectrogram ---
ax2.set_facecolor('none')
img = ax2.pcolormesh(
    time_ds, freqs, power_db,
    shading='gouraud', cmap='jet', vmin=vmin, vmax=vmax
)
ax2.set_ylim(freq_min, freq_max)
ax2.set_yticks(np.arange(0, freq_max + 1, 10))

# REMOVED: tick marks on top edge of wavelet (which were shared x-axis ticks bleeding in)
ax2.tick_params(axis='x', which='both', top=False)

cbar = fig.colorbar(img, ax=ax2, pad=0.01, fraction=0.02)
cbar.set_label("Power (dB)", color='black', fontsize=11, fontweight='bold')
cbar.ax.yaxis.set_tick_params(color='black', labelsize=10)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='black', fontweight='bold', fontsize=10)

# BOLDED + BIGGER text for all wavelet axis labels
ax2.set_xlabel("Time (s)", color='black', fontsize=13, fontweight='bold')
ax2.set_ylabel("Frequency (Hz)", color='black', fontsize=13, fontweight='bold')
ax2.tick_params(axis='both', colors='black', labelsize=11)
for label in ax2.get_xticklabels() + ax2.get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(11)

ax2.set_xticks(np.arange(start_time, end_time + 1, 1))
for spine in ax2.spines.values():
    spine.set_color('black')

plt.savefig("channel3_seizure_wavelet.png", dpi=300, transparent=True,
            bbox_inches='tight')
plt.show()