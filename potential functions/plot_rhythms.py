import numpy as np
import os
from functions.seizure_detection import detect_seizures
from functions.detect_ripples import detect_ripples
import matplotlib.pyplot as plt
import probeinterface as probe
from probeinterface import read_spikeglx
from probeinterface.plotting import plot_probe

def plot_rhythms(filename, meta):
    file_size = os.path.getsize(filename)
    total_values = file_size // 4
    rows = total_values // 385
    data = np.memmap(filename, dtype= 'float32', mode = 'r', shape = (rows, 384))
    data = data[:1000000,:]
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
        channel_vector = [seizure['channel'] for seizure in channels_to_plot]
        print(f'Channel list: {channel_vector}, channel size: {len(channel_vector)}')

       
        fig, (ax1, ax2) = plt.subplots(1,2)

        #plot example trace
        start_idx = int(channels_maxdur['start_time'] - 250)
        end_idx = int(channels_maxdur['end_time'] + 250)
        channel = channels_maxdur['channel']
        voltage = data[start_idx:end_idx, channel]
        ax1.plot(voltage)

        #plot probe 
        probe0 = probe.read_spikeglx(meta)
        print(f'Contact IDs shape: {probe0.contact_ids.shape}')
        print(f'Contact IDs: {probe0.contact_ids[:10]}')
        print(f'Contact position shape: {probe0.contact_positions.shape}')
        print(f'First few positions: {probe0.contact_positions[:5]}')
        print(f"Device channel indices: {probe0.device_channel_indices[:10] if hasattr(probe, 'device_channel_indices') else 'not found'}")


        print(f'PROBE: {probe0}')
        num_contact = probe0.get_contact_count()
        color_array = ['lightgrey'] * num_contact
        used_channels = probe.get_saved_channel_indices_from_spikeglx_meta(meta)
        print(f'spikeglx gets: {used_channels}')


        #create color map for probe highlighting
        for channel_num in channel_vector:
            if channel_num in used_channels and channel_num < num_contact:
                color_array[channel_num] = 'red'
            else:
                print(f'Warning: channel {channel_num} not found in probe')
        print(color_array)
        plot_probe(probe0, ax=ax2, contacts_colors = color_array, with_contact_id=False, with_device_index=False)
        plt.show()