#From experiment C to see if electrode insertion was in the hippocampus. Could be useful for future recordings.

import pyabf
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets

abf = pyabf.ABF('/media/ben3X/(C)LFP_Ripples/2026_03_06_STG_STG_CL_RED_CL_bilateral_100uA_100Hz_0002.abf')
abf.setSweep(sweepNumber=0, channel=1)
hpc_data_abf = abf.sweepY
fs_abf = abf.dataRate

def bandpass(data, low, high, fs, order=4):
    nyq = fs / 2
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, data)

ripple_abf = bandpass(hpc_data_abf, 100, 250, fs_abf)
theta_abf = bandpass(hpc_data_abf, 4, 10, fs_abf)

t = np.arange(len(hpc_data_abf)) / fs_abf
window_samples = 10 * fs_abf

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
plt.subplots_adjust(bottom=0.2)

l1, = axes[0].plot(t[:window_samples], hpc_data_abf[:window_samples], 'b', linewidth=0.5)
l2, = axes[1].plot(t[:window_samples], ripple_abf[:window_samples], 'k', linewidth=0.5)
l3, = axes[2].plot(t[:window_samples], theta_abf[:window_samples], 'purple', linewidth=0.5)

axes[0].set_ylabel('Raw LFP (V)')
axes[1].set_ylabel('Ripple (100-250Hz)')
axes[2].set_ylabel('Theta (4-10Hz)')
axes[2].set_xlabel('Time (s)')

ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03])
slider = widgets.Slider(ax_slider, 'Time (s)', 0, len(hpc_data_abf)/fs_abf - 10, valinit=0)

def update(val):
    start = int(slider.val * fs_abf)
    stop = start + window_samples
    for l, d in zip([l1, l2, l3], [hpc_data_abf, ripple_abf, theta_abf]):
        l.set_xdata(t[start:stop])
        l.set_ydata(d[start:stop])
    axes[0].set_xlim(t[start], t[stop])
    for ax in axes:
        ax.relim(); ax.autoscale_view(scalex=False)
    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()