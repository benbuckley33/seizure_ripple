import os
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import pandas as pd

files = { 'E023': ['/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin', [100,170]],
         'E075': ['/media/ben3X/(E)HPC_Acute/Raw/E075/E075_real_g0/E075_real_g0_imec0/E075_real_g0_t0.imec0.ap.bin', [130, 200]],
         'E078': ['/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_imec0/E078_g0_t0.imec0.ap.bin', [100,170]]}
animal_ids = ['E023', 'E075', 'E078']

total_channels = 385
padding = 20
fs = 30000
window_sec = .3
overlap_sec = .3
window = int(window_sec*fs)
overlap = int(window_sec*fs)


all_traces = []
r_dict = {}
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

        start_chunk = 0
        end_chunk = start_chunk + window
        rms_trace = []
        bin_times = []
        while end_chunk <= len(filtered_lfp):
            chunk = filtered_lfp[start_chunk:end_chunk, :]
            rms = np.sqrt(np.mean(chunk ** 2))
            rms_trace.append(rms)
            bin_times.append((start_chunk - filt_pad) / fs)
            start_chunk += overlap
            end_chunk = start_chunk + window
        all_traces.append(rms_trace)
        r_dict[seizure_id]['bin_time'] = bin_times
        r_dict[seizure_id]['power'] = rms_trace

rows = []
for seizure_id, info in r_dict.items():
    for bt, pw in zip(info['bin_time'], info['power']):
        rows.append({
            'seizure_uid': seizure_id,
            'animal': info['animal'],
            'seizure_idx': info['seizure_idx'],
            'bin_time': bt,
            'power': pw,
        })

df = pd.DataFrame(rows)
df.to_csv('/media/ben3X/(E)HPC_Acute/Processed/E023/lfp_power.csv', index = False)



print(r_dict['E023_4'])
all_traces = np.array(all_traces)
mean_trace = np.mean(all_traces, axis = 0)
sem_trace = np.std(all_traces, axis = 0) / np.sqrt(all_traces.shape[0])
time_axis = (np.arange(len(rms_trace)) * overlap - filt_pad) / fs
fig, ax = plt.subplots()
ax.plot(time_axis, mean_trace)
ax.fill_between(time_axis, mean_trace - sem_trace, mean_trace + sem_trace, alpha =0.3)
ax.axvline(0, linestyle = '--', color = 'black')
plt.show()
fig.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/peri_ictal_broadband_power.svg')


