import matplotlib.pyplot as plt
import numpy as np

animal_ids = ['E023']

# movement_path = '/media/ben3X/'
seizure_path = '/media/ben3X/(E)HPC_Acute/Processed/E023/seizures.npy'
ripple_path = '/media/ben3X/(E)HPC_Acute/Processed/E023/ripples.npy'

# movement = np.load(movement_path, mmap_mode = 'r', allow_pickle = True)
ripples = np.load(ripple_path, allow_pickle = True)
movement_bin_width = 0.1

for animal in animal_ids:
    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True).item()
    mask1 = np.isin(seizure_file['class'], [1])
    class1_seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    
    movement_speed = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/movement.npy', allow_pickle = True)


    pre_sec = 10
    post_sec = 10
    n_bins_pre = int(pre_sec / movement_bin_width)
    n_bins_post = int(post_sec / movement_bin_width)
    window_len = n_bins_pre + n_bins_post

    speed = []
    for (start, end) in class1_seizures:
        onset_bin = int(start / movement_bin_width)
        plt_start_bins = onset_bin - n_bins_pre
        plt_end_bins = onset_bin + n_bins_post

        # skip windows that would run off either edge of the recording
        if plt_start_bins < 0 or plt_end_bins > len(movement_speed):
            continue

        window = movement_speed[plt_start_bins:plt_end_bins]
        speed.append(window)

    speed = np.array(speed)  # shape: (n_seizures, window_len)

    mean_speed = np.mean(speed, axis=0)
    std_speed = np.std(speed, axis=0)
    sem_speed = std_speed / np.sqrt(len(speed))

    time_axis = np.arange(-n_bins_pre, n_bins_post) * movement_bin_width

    fig, ax = plt.subplots()
    ax.plot(time_axis, mean_speed, color='black', label='Mean speed')
    ax.fill_between(time_axis, 
                     mean_speed - sem_speed, 
                     mean_speed + sem_speed, 
                     alpha=0.3, color='gray', label='±SEM')
    ax.axvline(0, color='red', linestyle='--', label='Seizure onset')
    ax.set_xlabel('Time relative to seizure onset (s)')
    ax.set_ylabel('Speed (cm/s)')
    ax.set_title(f'{animal}: Speed relative to seizure onset (n={len(speed)})')
    ax.legend()
    plt.show()