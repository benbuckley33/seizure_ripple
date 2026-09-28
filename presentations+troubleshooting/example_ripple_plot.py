import os
import numpy as np
from scipy.signal import sosfiltfilt, butter
import matplotlib.pyplot as plt
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.npx_to_volts import npx_to_volts

fs = 1000
n_channels = 384   # sync channel already stripped in convert_to_lfp
hip_ch = (130, 160)   # fill in your hippocampal channel range
data_path = '/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
ripples_path = '/media/ben3X/(E)HPC_Acute/Processed/E023/sens_analysis/ripples5.npy'
save_dir = '/media/ben3X/(E)HPC_Acute/Figures/E023'  # where SVGs get saved
os.makedirs(save_dir, exist_ok=True)
seizure_times = '/media/ben3X/(E)HPC_Acute/Processed/E023/seizures.npy'
seizure_data = np.load(seizure_times, allow_pickle = True).item()
class_mask = np.isin(seizure_data['class'], [1])
seizures = list(zip(seizure_data['start_sec'][class_mask], seizure_data['end_sec'][class_mask]))




ripple_window = 2000  # samples

def bandpass(lfp, lfreq, hfreq, filt_order, fs=fs):
    sos = butter(filt_order, [lfreq, hfreq], btype='bandpass', output='sos', fs=fs)
    return sosfiltfilt(sos, lfp, axis=0)

# --- load ---
hip_channels = np.arange(hip_ch[0], hip_ch[1] + 1)
file_size = os.path.getsize(data_path)
n_samples = file_size // (n_channels * 4)
lfp = np.memmap(data_path, dtype='float32', mode='r', shape=(n_samples, n_channels))

raw_hpc = lfp[:, hip_channels]
#raw_hpc = npx_to_volts(lfp[:, hip_channels])
rip_band = bandpass(raw_hpc, 100, 250, 4)

ripple_times = np.load(ripples_path, allow_pickle=True)

#==================================================================
#for non-ictal ripple

# n_examples = 20
# indices = np.random.choice(len(ripple_times), min(len(ripple_times), n_examples), replace=False)
#==================================================================
#for ictal ripple

# ripple start times in seconds (ripple_times are in samples)
ripple_start_sec = np.array([int(r[0]) for r in ripple_times]) / fs

# True if the ripple start falls inside any seizure
in_seizure = np.zeros(len(ripple_times), dtype=bool)
for sz_start, sz_end in seizures:
    in_seizure |= (ripple_start_sec >= sz_start) & (ripple_start_sec <= sz_end)

seizure_ripple_idx = np.where(in_seizure)[0]
print(f'{len(seizure_ripple_idx)} of {len(ripple_times)} ripples occur during class-1 seizures')

n_examples = 20
indices = np.random.choice(seizure_ripple_idx, min(len(seizure_ripple_idx), n_examples), replace=False)
#==================================================================







figs = {}  # label -> fig, so we can save the chosen one(s) later

for count, i in enumerate(indices, start=1):
    start, end, chans = ripple_times[i]
    start, end = int(start), int(end)

    start_idx = start - (ripple_window // 2)
    end_idx = start + (ripple_window // 2)
    time_axis = np.linspace(start_idx / fs, end_idx / fs, ripple_window)

    best_channel = 10

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(time_axis, raw_hpc[start_idx:end_idx, best_channel], color='#2196f3')
    ax1.set_title('Raw HPC LFP')
    ax1.set_ylabel('uV')

    ax2.plot(time_axis, rip_band[start_idx:end_idx, best_channel], color='#0d47a1')
    ax2.set_title('HPC Bandpass (100-250Hz)')
    ax2.set_ylabel('uV')
    ax2.set_xlabel('Time (s)')

    ax1.axvspan(start / fs, end / fs, facecolor='green', alpha=0.5)
    ax2.axvspan(start / fs, end / fs, facecolor='green', alpha=0.5)

    fig.suptitle(f'Example #{count}  (ripple idx {i}, channel {hip_channels[best_channel]})')
    fig.tight_layout()
    plt.show()

    figs[str(count)] = (fig, i)

# --- ask which to save ---
choice = input(f'\nWhich example number(s) would you like to save as SVG? '
               f'(1-{len(figs)}, comma-separated, or blank to skip): ').strip()

if choice:
    chosen = [c.strip() for c in choice.split(',')]
    for c in chosen:
        if c in figs:
            fig, i = figs[c]
            out_path = os.path.join(save_dir, f'ripple_example_{c}_idx{i}.svg')
            fig.savefig(out_path, transparent=True)
            print(f'Saved example {c} -> {out_path}')
        else:
            print(f'"{c}" is not a valid example number, skipping.')
else:
    print('No examples saved.')