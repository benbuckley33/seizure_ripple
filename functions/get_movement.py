import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import sys
sys.path.append('/home/ben/Documents/ripseiz')
from functions.obx_to_probe_time import obx_to_probe_time

def get_movement(data, save_path, fs, obx_edges, probe_edges):
#===================================================================================
#Variables
#===================================================================================
    n_channels = 13     
    movement_channel = 1       
    volt_threshold = 400
    ball_diameter = 8 * 2.54
    ball_circ = np.pi * ball_diameter     
    ticks_per_rot = 96
    tick_distance = ball_circ / ticks_per_rot 
    bin_width_sec = 0.1
#===================================================================================
#Load in movement
#===================================================================================
    def load_movement(bin_path, n_channels, movement_channel):
        print(f"Loading {bin_path} ...")
        data = np.memmap(bin_path, dtype=np.int16, mode='r')
        data = data.reshape(-1, n_channels)
        movement = data[:, movement_channel].astype(np.float32)
        return movement
    movement = load_movement(data, n_channels, movement_channel)
#===================================================================================
#Find rising edge of TTL
#===================================================================================
    edge_bool = (movement > volt_threshold).astype(int)
    edge_bool = np.concatenate([[0], edge_bool, [0]])
    diff_bool = np.diff(edge_bool)
    rising_edge = np.where(diff_bool == 1)[0]
    rising_edge_secs = rising_edge / fs
    rising_probe = obx_to_probe_time(rising_edge_secs, obx_edges, probe_edges)
#===================================================================================
#Convert to speed, smooth, and plot
#===================================================================================
    t1 = obx_to_probe_time(len(movement) / fs, obx_edges, probe_edges)[0]
    bins = np.arange(0, t1, bin_width_sec)
    counts, bin_edges = np.histogram(rising_probe, bins)
    speed = counts * tick_distance * 10
    bin_centers = bin_edges[:-1] + bin_width_sec / 2
    smooth_win_sec = 5
    smooth_win_bins = int(smooth_win_sec / bin_width_sec)
    speed_smoothed = uniform_filter1d(speed, size=smooth_win_bins)
    fig, ax = plt.subplots()
    ax.plot(bin_centers, speed_smoothed)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Speed (cm/s)')
    plt.show()
    np.save(save_path, speed_smoothed, allow_pickle = True)
    print(f'File saved to {save_path}')


