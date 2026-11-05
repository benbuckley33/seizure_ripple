import numpy as np
import sys
sys.path.append('/home/ben/Documents/ripseiz')
from functions.get_csd import get_csd




seizure_file = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/E023/seizures.npy', allow_pickle = True).item()
mask= np.isin(seizure_file['class'],[1])
seizures = list(zip(seizure_file['start_sec'][mask], seizure_file['end_sec'][mask]))


file_path = '/media/ben4X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'

csd_chs = [100,130,160]
s1_ch = 300


csd_traces = {ch: [] for ch in csd_chs}
eeg_traces = []

for s,e in seizures:
    mid = (s + e) / 2
    pad = (e - s) / 2
    csd_all, _, avg_lfp, _ = get_csd(file_path, time = mid, padding = pad, channels = [0,384], bad_channels = [])
    for ch in csd_chs:
        csd_traces[ch].append(csd_all[:, ch // 2])
    eeg_traces.append(avg_lfp[:, s1_ch // 2])

from scipy.signal.windows import hann

def pooled_coherence(x_list, y_list, fs=1000, nperseg=500, overlap=0.5,
                     equal_weight=True):
    """
    x_list, y_list: lists of 1D arrays (one per seizure), same length within a seizure.
    Pools windows across seizures at the spectrum level, then computes coherence.
    Phase = angle(Sxy) with Sxy = X * conj(Y): positive means x leads y.
    """
    step = int(nperseg * (1 - overlap))
    win = hann(nperseg)
    freqs = np.fft.rfftfreq(nperseg, 1 / fs)

    Sxy = np.zeros(len(freqs), dtype=complex)
    Sxx = np.zeros(len(freqs))
    Syy = np.zeros(len(freqs))
    wsum = 0.0
    n_windows = 0

    for x, y in zip(x_list, y_list):
        n = min(len(x), len(y))
        x, y = np.asarray(x[:n], float), np.asarray(y[:n], float)
        starts = list(range(0, n - nperseg + 1, step))
        if not starts:
            continue
        w = 1.0 / len(starts) if equal_weight else 1.0   # each seizure counts equally
        for s in starts:
            xs = x[s:s + nperseg]; ys = y[s:s + nperseg]
            xs = (xs - xs.mean()) * win
            ys = (ys - ys.mean()) * win
            X, Y = np.fft.rfft(xs), np.fft.rfft(ys)
            Sxy += w * X * np.conj(Y)
            Sxx += w * np.abs(X) ** 2
            Syy += w * np.abs(Y) ** 2
            wsum += w
            n_windows += 1

    Sxy /= wsum; Sxx /= wsum; Syy /= wsum
    coh = np.abs(Sxy) ** 2 / (Sxx * Syy)
    imag_coh = np.abs(np.imag(Sxy)) / np.sqrt(Sxx * Syy)
    phase = np.angle(Sxy)
    return freqs, coh, imag_coh, phase, n_windows

import matplotlib.pyplot as plt

fs = 1000
fmax = 100
results = {}
for ch in csd_chs:
    results[ch] = pooled_coherence(csd_traces[ch], eeg_traces, fs=fs, nperseg=500)

n_win = results[csd_chs[0]][4]
# approximate 95% chance level for coherence with N independent windows
chance = 1 - 0.05 ** (1 / (n_win - 1))
print(f'{n_win} windows total, approx chance level = {chance:.2f}')

fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
for ch in csd_chs:
    f, coh, icoh, phase, _ = results[ch]
    k = f <= fmax
    axes[0].plot(f[k], coh[k], label=f'CSD ch {ch}')
    axes[1].plot(f[k], icoh[k], label=f'CSD ch {ch}')
    ph = np.where(coh > chance, phase, np.nan)      # only show phase where coherent
    axes[2].plot(f[k], ph[k], '.', label=f'CSD ch {ch}')

axes[0].axhline(chance, color='k', ls='--', lw=0.8)
axes[0].set_ylabel('Coherence'); axes[0].set_ylim(0, 1); axes[0].legend()
axes[1].set_ylabel('Imaginary coherence'); axes[1].set_ylim(0, 1)
axes[2].set_ylabel('Phase (rad), CSD rel. to EEG'); axes[2].set_ylim(-np.pi, np.pi)
axes[2].set_xlabel('Frequency (Hz)')
plt.tight_layout(); plt.show()
