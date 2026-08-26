import numpy as np
import matplotlib.pyplot as plt
import os

def freeze_thresholding(animal,
                        day,
                        fps,
                        motion_trace,
                        freeze_threshold = 5000,
                        frames_threshold = 45,
                        base_path = '/media/ben3X/(F)Tone_Shock'
                        ):

    freeze_bool_mask = motion_trace < freeze_threshold
    padded_mask = np.concatenate(([False], freeze_bool_mask, [False]))
    diff = np.diff(padded_mask.astype(int))
    start_cand = np.where(diff == 1)[0]
    end_cand = np.where(diff == -1)[0]
    final_bool = np.zeros(len(freeze_bool_mask), dtype = bool)
    for start, end in zip(start_cand, end_cand):
        if end - start >= frames_threshold:
            final_bool[start:end] = True
        
    percent_freezing = (final_bool.sum() / len(final_bool)) * 100
    print(f'{animal} was freezing {percent_freezing}% of the time on Day {day}!')
#=================================================
#Plot
#=================================================
    save_path = f'{base_path}/Figures/{animal}/Day{day}'
    os.makedirs(save_path, exist_ok = True)
    time_axis = np.arange(len(motion_trace)) / fps
    fig = plt.figure()
    ax = fig.add_subplot(1,1,1)
    ax.plot(time_axis, motion_trace)
    ax.set_title(f'{animal} Day {day} Motion')
    for i, (start, end) in enumerate(zip(start_cand, end_cand)):
        if end - start >= frames_threshold:
            ax.axvspan(start / fps, end / fps, facecolor = 'red', alpha = 0.3, label = 'Freezing' if i == 0 else None)
    ax.set_ylabel('Foregound pixels')
    ax.set_ylim(0,20000)
    ax.set_xlabel('Time (s)')
    fig.savefig(save_path)
    print(f'Plot saved to {save_path}')
    return final_bool