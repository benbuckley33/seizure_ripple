import numpy as np
import matplotlib.pyplot as plt

base_path = '/media/ben3X/(E)HPC_Acute/Processed/E023/spike_sorting/final_spikes'

spikes = np.load(f'{base_path}/spikes.npy', allow_pickle = True).item()
unit_depths = np.load(f'{base_path}/unit_depths.npy', allow_pickle = True).item()

s = sorted(unit_depths.items(), key = lambda x: x[1])
ascending_units = [x[0] for x in s]


start_win = 100000
end_win = 500000

colors = plt.cm.rainbow(np.linspace(0, 1, len(ascending_units)))
plt.figure()
for row, i in enumerate(ascending_units):
    unit_spikes = spikes[i]
    bool_unit = (unit_spikes >= start_win) & (unit_spikes <= end_win)
    unit_spikes = unit_spikes[bool_unit]
    spike_times = unit_spikes / 30000
    plt.eventplot(spike_times, lineoffsets = row, linelengths = 0.8, colors = colors[row])
plt.yticks(range(len(ascending_units))[::2], [unit_depths[i] for i in ascending_units][::2])
plt.show()
