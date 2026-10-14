import numpy as np
import os
import matplotlib.pyplot as plt
import json


animal_list = ['E023', 'E075', 'E078']
n_channels = 384
chan_file = '/media/ben4X/(E)HPC_Acute/Processed/E023/brain_alignment/channel_locations.json'



for animal in animal_list:
    seizure_times = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True)
    lfp_path = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/{animal}_lfp.npy'
    file_size = os.path.getsize(lfp_path)
    n_samples = file_size // (n_channels * 4)
    lfp = np.memmap(lfp_path, dtype = 'float32', mode = 'r', shape = (n_samples, n_channels))
    



    channel_location = []
    cont_chans = []
    hip_channels = []
    with open(chan_file, 'r') as f:
        chan_loc = json.load(f)
    for ch in chan_loc:
        if ch['brain_region'] == 'SS...':
            cortical_channel = ch
            break
    for ch in chan_loc:
        if ch['brain_region'] == 'CA1':
            hip_channels[0] = ch
            break
    for ch in chan_loc:
        if ch['brain_Region'] =='CA3'
    # for v in range(channels[0], channels[1]):
    #     channel_location.append(chan_loc[f'channel_{v}']['brain_region'])
    # for region, group in itertools.groupby(enumerate(channel_location), key = lambda pair:pair[1]):
    #     group = list(group)
    #     start_idx, end_idx = group[0][0], group[-1][0]
    #     cont_chans.append((region, start_idx +channels[0], end_idx+channels[0]))
   
    # unique_regions = sorted(set(region for region, _, _ in cont_chans))
    # cmap = plt.colormaps['tab20']
    # region_colors = {}
    # for i, region in enumerate(unique_regions):
    #     region_colors[region] = cmap(i / len(unique_regions))

    # for region, y_start, y_end in cont_chans:
    #     y_center = (y_end + y_start) / 2
    #     ax_sidebar.axhspan(y_start,y_end, alpha = 0.4, color = region_colors[region])
    #     if (y_end - y_start) >= 5:
    #         ax_sidebar.text(0.5, y_center, region, ha = 'center', va = 'center')
    #     ax_sidebar.set_xlim(0,1)
    #     ax_sidebar.set_xticks([])
    #     ax_sidebar.set_yticks([])