import numpy as np
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.load_eeg import load_eeg
from scipy import signal
import matplotlib.pyplot as plt
import os

animal_ids = ['E023']
eeg_data = { 'E023': '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.bin'
}
npx_data = { 'E023': '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'
}
rip_seizures = []
padding = 2000
fs = 1000
channel = 150
npx_fs = 30000
n_channels = 385

for animal in animal_ids:
    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True).item()
    mask = np.isin(seizure_file['class'], [1, 2])
    seizures = list(zip(seizure_file['start_sec'][mask], seizure_file['end_sec'][mask]))
    ripples = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/ripples.npy', allow_pickle = True)

    for start, end in seizures:
        for ripple in ripples:
            if (ripple[0] / 1000) >= start and (ripple[0] / 1000) <= end:
                rip_seizures.append((start, end, ripple[0], ripple[1]))
                break

    lfp = load_eeg(eeg_data['E023'])
    for start, end, rip_s, rip_e in rip_seizures:
        start_sec = start
        end_sec = end
        padding_sec = padding / fs
        start_lfp = int(start_sec * fs)
        end_lfp = int(end_sec * fs)
        ripseiz = lfp[start_lfp - padding:end_lfp + padding]
        sos = signal.butter(4, [3, 7], btype='bandpass', fs=fs, output='sos')
        filtered = signal.sosfiltfilt(sos, ripseiz, axis=0)
        analytic = signal.hilbert(filtered, axis=0)
        power = np.abs(analytic) ** 2
        time_axis = np.arange(len(power)) / fs
        fig, (ax, ax2, ax3) = plt.subplots(3,1)
        ax.plot(time_axis, power)
        ax.axvspan(rip_s / 1000 - (start / fs) + padding / fs, rip_e / 1000 - (start / fs) + padding / fs)
        ax2.plot(time_axis, ripseiz)
        

        hip_chan = npx_data['E023']
        file_size = os.path.getsize(hip_chan)
        rows = (file_size // 2) // n_channels
        data = np.memmap(hip_chan, dtype='int16', mode='r', shape=(rows, n_channels))
        
        start_sample = int((start_sec - padding_sec) * npx_fs)
        end_sample = int((end_sec + padding_sec) * npx_fs)
        hip_data = data[start_sample:end_sample, channel]
        target_samples = int(round(len(hip_data) / (npx_fs / fs)))
        ds_hip = signal.resample(hip_data, target_samples)
        sos_hip = signal.butter(4, [3, 7], btype='bandpass', fs=fs, output='sos')
        filtered_hip = signal.sosfiltfilt(sos_hip, ds_hip, axis=0)
        analytic_hip = signal.hilbert(filtered_hip, axis=0)
        power_hip = np.abs(analytic_hip) ** 2
        ax3.plot(time_axis, power_hip)
        plt.show()




print(len(rip_seizures))


#first have to change the seizure loading to only load in type 1 and 2 seizures
#then load in eeg, filter to 3-7 hz and get hilbert power and graph that trace over the seizures with ripples
#indicate where the seizure is within the power trace


