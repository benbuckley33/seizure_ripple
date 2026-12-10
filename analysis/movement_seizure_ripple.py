import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 10,
    "svg.fonttype": "none",
})
#===================================================================================
#Define Variables
#===================================================================================
animal_ids = ['E023', 'E075', 'E078']
seizure_plot_start = 15
seizure_plot_end = 15
ripple_plot_start = 30
ripple_plot_end = 30
movement_bin_width = 0.1
fs = 1000
#===================================================================================
#Seizure Movement relationship
#===================================================================================
speed_seiz = []
single_speed_seiz = []

for animal in animal_ids:
    seizure_file = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True).item()
    mask1 = np.isin(seizure_file['class'], [1,2])
    class1_seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    movement = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/movement.npy', allow_pickle = True)
    for (start,end) in class1_seizures:
        plt
        plt_start_bins = int((start - seizure_plot_start) / movement_bin_width)
        plt_end_bins = int((start + seizure_plot_end) / movement_bin_width)
        if plt_start_bins < 0 or plt_end_bins > len(movement):
            continue
        speed_seiz.append(movement[plt_start_bins:plt_end_bins])
        single_speed_seiz.append(movement[plt_start_bins])
speed_seiz = np.array(speed_seiz)
mean_speed = np.mean(speed_seiz, axis = 0)
std_speed = np.std(speed_seiz, axis = 0)
sem_speed = std_speed / np.sqrt(len(speed_seiz))
n_bins = mean_speed.shape[0]
time_axis =  np.arange(-seizure_plot_start, seizure_plot_end, movement_bin_width)[:n_bins]
fig, ax = plt.subplots()
ax.plot(time_axis, mean_speed, color = 'black', label = 'Average speed')
ax.fill_between(time_axis, mean_speed - sem_speed, mean_speed + sem_speed, color = 'grey', alpha = 0.3, label = '±SEM')
ax.set_ylabel('Speed (cm/s)')
ax.set_xlabel('Time relative to seizure onset (s)')
ax.set_title('Peri-ictal speed')
ax.legend()
plt.show()
fig.savefig(f'/media/ben4X/(E)HPC_Acute/Figures/{animal_ids}_seizure_movement.svg',transparent=True)

#===================================================================================
#Ripple Movement relationship
#===================================================================================
speed_rip = []
single_speed_rip = []
for animal in animal_ids:
    ripples = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/ripples.npy', allow_pickle = True)
    movement = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/movement.npy', allow_pickle = True)
    for (start, end, channels) in ripples:
        start_secs = start / fs
        plt_start_bins = int((start_secs - ripple_plot_start) / movement_bin_width)
        plt_end_bins = int((start_secs + ripple_plot_start) / movement_bin_width)
        if plt_start_bins < 0 or plt_end_bins > len(movement):
            continue
        speed_rip.append(movement[plt_start_bins:plt_end_bins])
        single_speed_rip.append(movement[plt_start_bins])
speed_rip = np.array(speed_rip)
mean_rip_speed = np.mean(speed_rip, axis = 0)
std_rip_speed = np.std(speed_rip, axis = 0)
sem_rip_speed = std_rip_speed / np.sqrt(len(speed_rip))
n_bins_rip = mean_rip_speed.shape[0]
time_axis_rip = np.arange(-ripple_plot_start, ripple_plot_start, movement_bin_width)[:n_bins_rip]
fig2, ax2 = plt.subplots()
ax2.plot(time_axis_rip, mean_rip_speed, color = 'darkgreen', label = 'Average speed')
ax2.fill_between(time_axis_rip, mean_rip_speed - sem_rip_speed, mean_rip_speed + sem_rip_speed, color = 'green', alpha = 0.3, label = '±SEM')
ax2.set_ylabel('Speed (cm/s)')
ax2.set_xlabel('Time (s) relative to ripple onset')
ax2.set_title('Peri-ripple speed')
ax2.legend()
plt.show()
fig2.savefig(f'/media/ben4X/(E)HPC_Acute/Figures/{animal_ids}_ripple_movement.svg',transparent=True)


#===================================================================================
#Seizure/Ripple additional graphs
#===================================================================================
movement_bin_width = 0.1
speed_seiz_vals = np.array(single_speed_seiz)
bin_edges = np.arange(0, speed_seiz_vals.max() + movement_bin_width, movement_bin_width)
counts, edges = np.histogram(speed_seiz_vals, bins=bin_edges)
bin_centers = (edges[:-1] + edges[1:]) / 2

fig3, ax3 = plt.subplots()
ax3.hist(speed_seiz_vals, bins=np.arange(0, speed_seiz_vals.max() + 1, .5), color='black')
ax3.set_xlabel('Speed (cm/s)')
ax3.set_ylabel('Number of events')
ax3.set_title('Seizure events by speed')
ax3.set_xlim(0,8)
plt.show()
fig3.savefig(f'/media/ben4X/(E)HPC_Acute/Figures/{animal_ids}_seizure_movement_histogram.svg',transparent=True)

speed_rip_vals = np.array(single_speed_rip)
bin_edges_rip = np.arange(0, speed_rip_vals.max() + movement_bin_width, movement_bin_width)
counts_rip, edges_rip = np.histogram(speed_rip_vals, bins=bin_edges_rip)
bin_centers_rip = (edges_rip[:-1] + edges_rip[1:]) / 2

fig4, ax4 = plt.subplots()
ax4.hist(speed_rip_vals, bins=np.arange(0, speed_rip_vals.max() + 1, .5), color='black')
ax4.set_xlabel('Speed (cm/s)')
ax4.set_ylabel('Number of events')
ax4.set_title('Ripple events by speed')
ax4.set_xlim(0,8)
plt.show()
fig4.savefig(f'/media/ben4X/(E)HPC_Acute/Figures/{animal_ids}_ripple_movement_histogram.svg',transparent=True)