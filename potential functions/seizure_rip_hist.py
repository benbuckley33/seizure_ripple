import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 

animal_ids = ['E023', 'E075', 'E078']
fs = 1000
padding = 20 * fs
animal_colors = ['#4477AA', '#EE6677', "#CEAE1E"] 

bin_width = 0.5
edges = np.arange(-20, 20 + bin_width, bin_width)
bin_centers = edges[:-1] + bin_width / 2
csv_rows = []
thresholds = [5,4,3,2]
#===========================================================================================
#Load in seizures
#===========================================================================================
all_animal_rip_time = {c: [] for c in ['Class 1', 'Class 2', 'Class 1 + 2']}
all_animal_seiz_dur = {c: [] for c in ['Class 1', 'Class 2', 'Class 1 + 2']}

for animal in animal_ids:

    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True).item()
    mask1, mask2, mask1_2 = np.isin(seizure_file['class'], [1]), np.isin(seizure_file['class'], [2]), np.isin(seizure_file['class'], [1, 2])
    class1_seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    class2_seizures = list(zip(seizure_file['start_sec'][mask2], seizure_file['end_sec'][mask2]))
    class1_2_seizures = list(zip(seizure_file['start_sec'][mask1_2], seizure_file['end_sec'][mask1_2]))
    seizure_classes = {
        'Class 1': class1_seizures,
        'Class 2': class2_seizures,
        'Class 1 + 2': class1_2_seizures,
    }
    for thr in thresholds:
        ripples= np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/sens_analysis/ripples{thr}.npy', allow_pickle = True)

        rip_start_sec = np.asarray(ripples)[:,0] / fs
        for idx in np.where(mask1_2)[0]:
            start_sec = seizure_file['start_sec'][idx]
            rel = rip_start_sec - start_sec
            counts, _ = np.histogram(rel, bins = edges)
            for t, c in zip(bin_centers, counts):
                csv_rows.append({
                    'mouse': animal,
                    'threshold': thr,
                    'seizure_id': int(idx),
                    'seizure_class': int(seizure_file['class'][idx]),
                    'bin_time': t,
                    'ripple_count': int(c),
                })
    #===========================================================================================
    #Get seizure and relative ripple times
    #===========================================================================================
    #     rel_rip_time = {}
    #     rast_rip_times = {}
    #     seizure_dur = {}
    #     for classes, seizures in seizure_classes.items():
    #         rel_rip_time[classes] = []
    #         seizure_dur[classes] = []
    #         rast_rip_times[classes] = []
    #         this_animal_rips = [] 
    #         for i, (start, end) in enumerate(seizures):
    #             rast_per_seizure = []
    #             dur = end - start
    #             seizure_dur[classes].append(dur)
    #             all_animal_seiz_dur[classes].append(dur)
    #             start = int(start * fs)
    #             end = int(end * fs)
    #             hist_start = start - padding
    #             hist_end = start + padding
    #             for h, (s,e, useless) in enumerate(ripples):
    #                 rip_bool = s > hist_start and s < hist_end
    #                 if rip_bool:
    #                     rel_rip_time[classes].append(s - start)
    #                     this_animal_rips.append(s - start)
    #                     rast_per_seizure.append(s - start)
    #             rast_rip_times[classes].append(np.array(rast_per_seizure) / fs)
    #         rel_rip_time[classes] = np.array(rel_rip_time[classes]) / fs
    #         all_animal_rip_time[classes].append(np.array(this_animal_rips) / fs)  # append per-animal array
    # #===========================================================================================
    # #Per animal histogram plotting
    # #===========================================================================================
    #     fig, axes = plt.subplots(3, 1, figsize = (8,11))
    #     fig.suptitle(f'{animal} Peri_Seizure Ripple Histogram')
    #     for ax, (classes, times) in zip(axes, rel_rip_time.items()):
    #         ax.hist(times, bins = 80)
    #         ax.set_title(f'{classes} Seizures (n = {len(seizure_classes[classes])})')
    #         ax.set_xlabel('Time (s) relative to seizure start')
    #         ax.set_ylabel('Ripple count')
    #         ax.axvspan(0, np.mean(seizure_dur[classes]), facecolor = 'green', alpha = 0.3, label = 'Average seizure duration')
    #         ax.legend()
    #     fig.savefig(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/{animal}_peri_seizure_hist.svg',
    #                 transparent=True, bbox_inches='tight')
    # #===========================================================================================
    # #Raster plotting
    # #===========================================================================================
    #     fig2, axes2 = plt.subplots(3, 1, figsize = (8, 11))
    #     fig2.suptitle(f'{animal} Peri Seizure Ripple Raster')
    #     for ax2, (classes, times) in zip (axes2, rast_rip_times.items()):
    #         for row, rip_times in enumerate(times):
    #             ax2.eventplot(rip_times, lineoffsets = row, colors = 'black')
    #             ax2.fill_betweenx([row - 0.4, row + 0.4], 0, seizure_dur[classes][row], color='green', alpha=0.3)
    #         ax2.set_title(f'{classes} Seizures (n = {len(seizure_classes[classes])})')
    #         ax2.set_xlabel('Time (s) relative to seizure start')
    #         ax2.set_ylabel('Seizure #')
    #     plt.tight_layout()
    #     fig2.savefig(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/{animal}_peri_seizure_raster.svg',
    #                 transparent=True, bbox_inches='tight')
    # #===========================================================================================
    # #All animal STACKED histogram plotting
    # #===========================================================================================
    # fig3, axes3 = plt.subplots(3, 1, figsize = (8,11))
    # fig3.suptitle(f'Peri_Seizure Ripple Histogram (n = {len(animal_ids)} Animals)')
    # for ax3, (classes, per_animal_times) in zip(axes3, all_animal_rip_time.items()):
    #         ax3.hist(per_animal_times, bins = 80, stacked = True,
    #                 color = animal_colors, label = animal_ids)
    #         ax3.set_title(f'{classes} Seizures (n = {len(all_animal_seiz_dur[classes])})')
    #         ax3.set_xlabel('Time (s) relative to seizure start')
    #         ax3.set_ylabel('Ripple count')
    #         ax3.axvspan(0, np.mean(all_animal_seiz_dur[classes]), facecolor = 'green', alpha = 0.3, label = 'Average seizure duration')
    #         ax3.legend()
    # plt.tight_layout()
    # fig3.savefig(f'/media/ben3X/(E)HPC_Acute/Processed/{animal_ids}.svg',
    #             transparent=True, bbox_inches='tight')
    # plt.show()

out_df = pd.DataFrame(csv_rows)
out_df.to_csv('/media/ben3X/(E)HPC_Acute/Processed/sens_analysis/ripples.csv')