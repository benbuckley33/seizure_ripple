import numpy as np
import scipy.io
from scipy import signal
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

MAT_PATH = '/media/ben3X/(C)LFP_Ripples/Raw/01_29_24/01_29_24.mat'
SEIZURE_ONSETS_PATH = '/media/ben3X/(C)LFP_Ripples/Raw/01_29_24/seizure_onsets.csv'

fs = 1000
hpc = 'x14'
cort = 'x13'

mat = scipy.io.loadmat(MAT_PATH, variable_names=['x14', 'x13'])
hpc_ch  = mat[hpc].squeeze().astype(np.float32) * 1e6
cort_ch = mat[cort].squeeze().astype(np.float32) * 1e6
lfp = np.stack([hpc_ch, cort_ch], axis=1)
print(lfp.shape)

# --- Ripple filter and envelope on full HPC channel ---
def bandpass(data, low, high, fs, order=4):
    sos = signal.butter(order, [low / (fs/2), high / (fs/2)], btype='band', output='sos')
    return signal.sosfiltfilt(sos, data, axis=0)

def rms_envelope(data, fs, win_sec=0.025):
    win_samples = max(1, int(round(win_sec * fs)))
    kernel = np.ones(win_samples) / win_samples
    return np.sqrt(np.convolve(data.astype(np.float64)**2, kernel, mode='same')).astype(np.float32)

hpc_ripple = bandpass(hpc_ch, 100, 250, fs).astype(np.float32)
hpc_ripple_env = rms_envelope(hpc_ripple, fs, win_sec=0.025)

# Load onset times and convert to samples
onsets_sec = np.loadtxt(SEIZURE_ONSETS_PATH)
onsets_samples = (onsets_sec * fs).astype(int)

front_buffer = 2 * fs
end_buffer = 5 * fs

with PdfPages('/media/ben3X/(C)LFP_Ripples/Figures/seizures.pdf') as pdf:
    for idx in onsets_samples:
        time_start = max(0, idx - front_buffer)
        time_end = min(len(lfp), idx + end_buffer)
        plot_segment = lfp[time_start:time_end]
        ripple_seg = hpc_ripple[time_start:time_end]
        env_seg = hpc_ripple_env[time_start:time_end]
        t = np.arange(len(plot_segment)) / fs

        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

        axes[0].plot(t, plot_segment[:, 0], 'b', linewidth=0.5)
        axes[0].set_ylabel('HPC (uV)')

        axes[1].plot(t, plot_segment[:, 1], 'r', linewidth=0.5)
        axes[1].set_ylabel('Cortex (uV)')

        axes[2].plot(t, ripple_seg, color='purple', linewidth=0.5)
        axes[2].set_ylabel('HPC Ripple\n100-250Hz (uV)')

        axes[3].plot(t, env_seg, color='green', linewidth=0.8)
        axes[3].set_ylabel('Ripple\nEnvelope (uV)')
        axes[3].set_xlabel('Time (s)')

        pdf.savefig(fig)
        plt.close(fig)





