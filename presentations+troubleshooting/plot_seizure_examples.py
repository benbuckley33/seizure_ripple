#plots examples of type 1/2 seizures

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample

animal_ids = ['E023']
n_channels = 13
eeg_channel = 2
orig_fs = 30303
fs = 1000

def load_eeg(bin_path, n_channels, eeg_channel):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    target_samples = int(round(len(eeg) / (orig_fs / fs)))
    ds_eeg = resample(eeg, target_samples)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds_eeg

for animal in animal_ids:
    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle=True).item()
    mask1 = np.isin(seizure_file['class'], [1])
    mask2 = np.isin(seizure_file['class'], [2])

    class1_seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    class2_seizures = list(zip(seizure_file['start_sec'][mask2], seizure_file['end_sec'][mask2]))
    seizure_classes = {'Class 1': class1_seizures, 'Class 2': class2_seizures}
    counts_to_volts = 5 / 32768
    amp_gain = 2000
    eeg = load_eeg(
        f'/media/ben3X/(E)HPC_Acute/Raw/{animal}/{animal}_real_g0/{animal}_real_g0_t0.obx0.obx.bin',
        n_channels, eeg_channel
    )
    eeg = eeg * counts_to_volts / amp_gain * 1e6

    # pick example #1 from each class
    class1_start, class1_end = seizure_classes['Class 1'][2]
    class2_start, class2_end = seizure_classes['Class 2'][2]

    # convert seconds -> sample indices in the DOWNSAMPLED (1000 Hz) trace
    c1_i0, c1_i1 = int(round(class1_start * fs)), int(round(class1_end * fs))
    c2_i0, c2_i1 = int(round(class2_start * fs)), int(round(class2_end * fs))

    seg1 = eeg[c1_i0:c1_i1]
    seg2 = eeg[c2_i0:c2_i1]

    time_axis_1 = np.arange(len(seg1)) / fs
    time_axis_2 = np.arange(len(seg2)) / fs

    fig, (ax1, ax2) = plt.subplots(2, 1)
    ax1.plot(time_axis_1, seg1)
    ax1.set_title(f'{animal} — Class 1 example (dur {class1_end-class1_start:.2f}s)')
    ax1.set_xlabel('Time (s)')

    ax2.plot(time_axis_2, seg2)
    ax2.set_title(f'{animal} — Class 2 example (dur {class2_end-class2_start:.2f}s)')
    ax2.set_xlabel('Time (s)')

    plt.tight_layout()
    plt.show()


    fig.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/seiz_example_traces.svg', transparent=True)