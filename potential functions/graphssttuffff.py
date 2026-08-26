import numpy as np
import matplotlib.pyplot as plt

spikes = np.load('/media/ben3X/SPIKE_SORTING/MS/final_spikes/ms9_karpov_unit_spikes.npy', allow_pickle = True).item()
print(spikes)
seizure_times = [1510.3550, 1732.3196, 1919.1275, 1954.7521,3568.1983]
seizure_start = seizure_times[4]  
window_before = 2  
window_after = 5   
spike_fs = 30000

# Convert to samples
start_sample = (seizure_start - window_before) * spike_fs
end_sample = (seizure_start + window_after) * spike_fs


relative_spike_times = {} 

for unit_id, spike_times in spikes.items():
    seizure_spikes = spike_times[(spike_times > start_sample) & (spike_times < end_sample)]
    relative_spikes = (seizure_spikes - seizure_start * spike_fs) / spike_fs
    relative_spike_times[unit_id] = relative_spikes

spike_trains = []
unit_ids = []

for unit_id in sorted(relative_spike_times.keys()):
    spike_trains.append(relative_spike_times[unit_id])
    unit_ids.append(unit_id)

plt.eventplot(spike_trains, linelengths=0.8)
plt.xlabel('Time relative to seizure (s)')
plt.ylabel('Unit')
plt.axvline(x=0, color='red', linestyle='--', label='Seizure start')
plt.legend()
plt.show()