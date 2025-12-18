import numpy as np
import os
from functions.seizure_detection import detect_seizures
import matplotlib.pyplot as plt
from probeinterface import read_spikeglx
from probeinterface.plotting import plot_probe

def plot_rhythms(filename, data_index = data[:,:], consecutive_channels = 5):
    file_size = os.path.getsize(filename)
    total_values = file_size // 4
    rows = total_values // 385
    data = np.memmap(filename, dtype= 'float32', mode = 'r', shape = (rows, 384))
    seizures = detect_seizures(data)

    plotted_seizures = []

    for i, seizure in enumerate(seizures):
        
        if i in plotted_seizures:
            continue
        
        reference_time = seizure['start_time']
        reference_channel = seizure['channel']
        channels_to_plot = [seizure]
        plotted_seizures.append(i)
        
        for j, other_seizures in enumerate(seizures):
            if i == j:
                continue
            if abs(other_seizures['start_time'] - reference_time) < 500:
                channels_to_plot.append(other_seizures)
                plotted_seizures.append(j)
        
        channels_maxdur = max(channels_to_plot, key = lambda x: x['duration'])


        seizure_positions = []

        for channel_seizure in channels_to_plot:
            channel_num = channel_seizure['channel']
            idx = np.where(probe.device_channel_indices == channel_num)[0][0]
            pos = probe.contact_positions[idx]
            seizure_positions.append(pos)
        
        fig, (ax1, ax2) = plt.subplots(1,2)
        start_idx = channels_maxdur['start_idx'] - .250
        end_idx = channels_maxdur['end_idx'] - .250
        
    
