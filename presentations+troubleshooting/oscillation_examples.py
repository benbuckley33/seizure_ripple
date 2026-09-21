import os
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
raw_file = '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'
total_channels = 385
fs_raw = 30000
ch_range = [0, 383]

# name: (low, high, display_window_sec, decimation_factor)
# decimation_factor of 1 means "use full raw rate" (needed for ripples).
# For everything else we decimate hard since we only need <200Hz content -
# this is the single biggest speedup.
bands = {
    'delta':  (1,   4,   4.0,  24),   # -> ~1250 Hz
    'theta':  (4,   10,  2.0,  24),
    'alpha':  (8,   12,  1.5,  24),
    'beta':   (12,  30,  0.75, 12),   # -> ~2500 Hz
    'gamma':  (30,  90,  0.3,  6),    # -> ~5000 Hz
    'ripple': (150, 250, 0.15, 2),    # -> ~15000 Hz (ripples need the rate)
}

display_window_sec = 1.0
out_dir = '/media/ben3X/(E)HPC_Acute/Figures/E023/oscillation_examples'
os.makedirs(out_dir, exist_ok=True)

# ----------------------------------------------------------------------
# LOAD (memmap only — no data pulled into RAM yet)
# ----------------------------------------------------------------------
file_size = os.path.getsize(raw_file)
rows = (file_size // 2) // total_channels
data = np.memmap(raw_file, dtype='int16', mode='r', shape=(rows, total_channels))
data = data[:, ch_range[0]:ch_range[1]]
n_samples, n_channels = data.shape
print(f'{n_samples/fs_raw:.1f} s, {n_channels} channels available')

def bandpass(x, low, high, fs, order=4):
    sos = signal.butter(order, [low, high], btype='bandpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x, axis=0)

results = {}

CHANNEL_BATCH = 32  # bounds memory regardless of how many channels total

for band_name, (low, high, disp_win, decim) in bands.items():
    print(f'{band_name}: decimating x{decim}, filtering, scanning...')

    fs = fs_raw / decim
    smooth_samps = max(1, int(disp_win * fs / 4))

    best_power = -np.inf
    best_sample_decim = None
    best_channel = None

    # ---- process channels in batches so sosfiltfilt's internal float64
    # upcast never has to hold more than CHANNEL_BATCH channels at once
    for ch_start in range(0, n_channels, CHANNEL_BATCH):
        ch_end = min(ch_start + CHANNEL_BATCH, n_channels)

        # decimate via slicing (cheap), just this channel batch
        sub = np.asarray(data[::decim, ch_start:ch_end], dtype=np.float32)
        sub -= sub.mean(axis=0, keepdims=True)

        filtered = bandpass(sub, low, high, fs)

        power = filtered ** 2
        envelope = uniform_filter1d(power, size=smooth_samps, axis=0, mode='nearest')

        peak_flat = np.argmax(envelope)
        peak_sample_decim, peak_ch_local = np.unravel_index(peak_flat, envelope.shape)
        peak_val = envelope[peak_sample_decim, peak_ch_local]

        if peak_val > best_power:
            best_power = peak_val
            best_sample_decim = peak_sample_decim
            best_channel = ch_start + peak_ch_local

    peak_sample_decim = best_sample_decim
    peak_channel = best_channel
    peak_sample_raw = peak_sample_decim * decim

    # ---- Step 5: re-extract a clean high-res snippet around the peak
    # for display (short enough that filtfilt cost is negligible)
    pad_sec = 0.5
    half_disp = int((display_window_sec / 2) * fs_raw)
    pad_samps = int(pad_sec * fs_raw)
    start = max(0, peak_sample_raw - half_disp - pad_samps)
    end = min(n_samples, peak_sample_raw + half_disp + pad_samps)

    raw_snip = np.asarray(data[start:end, peak_channel], dtype=np.float64)
    raw_snip -= raw_snip.mean()
    filt_snip = bandpass(raw_snip, low, high, fs_raw)

    trim = pad_samps
    filt_trim = filt_snip[trim:-trim] if trim > 0 else filt_snip
    t = np.arange(len(filt_trim)) / fs_raw

    results[band_name] = {
        'channel': peak_channel + ch_range[0],
        't': t,
        'filtered': filt_trim,
    }
    print(f'  -> ch {peak_channel + ch_range[0]}, peak at t={peak_sample_raw/fs_raw:.1f}s')

# ----------------------------------------------------------------------
# PLOT
# ----------------------------------------------------------------------
fig, axes = plt.subplots(len(bands), 1, figsize=(8, 10), sharex=True)
for ax, (band_name, r) in zip(axes, results.items()):
    ax.plot(r['t'], r['filtered'], lw=0.8, color='k')
    low, high, _, _ = bands[band_name]
    ax.set_ylabel(f'{band_name}\n({low}-{high} Hz)', rotation=0,
                   ha='right', va='center', fontsize=9)
    ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)

axes[-1].set_xlabel('Time (s)')
plt.tight_layout()
fig_path = os.path.join(out_dir, 'oscillation_examples.png')
plt.savefig(fig_path, dpi=200)
print(f'\nSaved to {fig_path}')