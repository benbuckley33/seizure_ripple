import numpy as np
import matplotlib.pyplot as plt

N_CHANNELS   = 13       # total channels in the .bin file
EEG_CHANNEL  = 2       # 0-indexed channel with your EEG signal
ORIG_FS      = 30303   # original sampling rate from .meta file
TARGET_FS    = 100     # what the model expects
CHUNK_SIZE   = 2000    # samples per chunk at 100 Hz (= 20 seconds)
THRESHOLD    = 0.5     # probability threshold for seizure classification
MIN_DUR_SEC  = 1.0  

def load_eeg(bin_path, n_channels=N_CHANNELS, eeg_channel=EEG_CHANNEL):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/ORIG_FS/60:.1f} min) at {ORIG_FS} Hz")
    return eeg

eeg = load_eeg('/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.bin')

seizure_times = np.load('/media/ben3X/(E)HPC_Acute/Processed/E023/seizure_times.npy')
print(seizure_times[1][1])


for i, (start_sec, end_sec) in enumerate(seizure_times):
    start = int(start_sec * ORIG_FS)
    end = int(end_sec * ORIG_FS)
    plt_start = max(0, start - 2 * ORIG_FS)
    plt_end = min(len(eeg), end + 2 * ORIG_FS)
    t = np.arange(plt_start, plt_end) / ORIG_FS

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, eeg[plt_start:plt_end], lw=0.5, color='black')
    ax.axvspan(start_sec, end_sec, color='red', alpha=0.3, label='detected seizure')
    ax.set_xlabel('Time (s)')
    ax.set_title(f'Seizure {i+1} of {len(seizure_times)}  |  {start:.1f}s – {end:.1f}s  (duration: {end-start:.1f}s)')
    ax.legend()
    plt.tight_layout()
    plt.show() 
    