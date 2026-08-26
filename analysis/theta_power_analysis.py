import numpy as np
from scipy.signal import hilbert, butter, sosfiltfilt
import matplotlib.pyplot as plt
import os
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import binned_statistic

fs = 1000
window_secs = 2
win_samp = fs * window_secs

def bandpass(lfp, lfreq, hfreq, filt_order):
    sos = butter(filt_order, [lfreq, hfreq], btype='bandpass', output='sos', fs=fs)
    return sosfiltfilt(sos, lfp, axis=0)

def power(filt_lfp):
    hilb = hilbert(filt_lfp, axis=0)
    return np.abs(hilb) ** 2

def process_animal(animal, hip_ch_1, hip_ch2, n_channels=384):
    data = f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/{animal}_lfp.npy'
    file_size = os.path.getsize(data)
    n_samples = file_size // (n_channels * 4)
    lfp = np.memmap(data, dtype='float32', mode='r', shape=(n_samples, n_channels))
    hip_lfp = lfp[:, hip_ch_1:hip_ch2]
    n_hip_ch = hip_ch2 - hip_ch_1

    theta_power = power(bandpass(hip_lfp, 6, 10, 4))
    delta_power = power(bandpass(hip_lfp, 0.5, 4, 4))

    n_windows = int(len(theta_power) / win_samp)
    n_samp_trunc = n_windows * win_samp

    theta_power = theta_power[:n_samp_trunc].reshape(n_windows, win_samp, n_hip_ch).mean(axis=(1, 2))
    delta_power = delta_power[:n_samp_trunc].reshape(n_windows, win_samp, n_hip_ch).mean(axis=(1, 2))
    ratio = theta_power / delta_power

    min_idx, max_idx = np.argmin(ratio), np.argmax(ratio)
    min_sample, max_sample = min_idx * win_samp, max_idx * win_samp
    low_trace = hip_lfp[min_sample: min_sample + win_samp, :].mean(axis=1)
    high_trace = hip_lfp[max_sample: max_sample + win_samp, :].mean(axis=1)
    low_info = {'animal': animal, 'ratio': ratio[min_idx], 'time_sec': min_sample / fs, 'trace': low_trace}
    high_info = {'animal': animal, 'ratio': ratio[max_idx], 'time_sec': max_sample / fs, 'trace': high_trace}

    ripples = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/ripples.npy', allow_pickle=True)
    window_index = []
    for (start, end, channels) in ripples:
        if start >= n_samp_trunc:
            continue
        window_index.append(int(start / win_samp))
    window_index = np.array(window_index)
    values, counts = np.unique(window_index, return_counts=True)
    full_array = np.zeros(len(ratio))
    for value, count in zip(values, counts):
        full_array[value] = count

    df = pd.DataFrame({'theta_power': ratio, 'ripple_count': full_array, 'animal': animal})
    return df, low_info, high_info


# ---- loop over animals ----
animal_configs = [
    ('E023', 165, 175),
    ('E075', 157, 167),   # <- put real channel ranges in here
    ('E078', 140, 150),      # <- third animal
]

dfs = []
low_candidates = []
high_candidates = []
for a, c1, c2 in animal_configs:
    df_a, low_info, high_info = process_animal(a, c1, c2)
    dfs.append(df_a)
    low_candidates.append(low_info)
    high_candidates.append(high_info)

df = pd.concat(dfs, ignore_index=True)

# pick the single lowest and single highest ratio example across all animals
low_example = min((d for d in low_candidates if d['animal'] != 'E075'), key=lambda d: d['ratio'])
high_example = max(high_candidates, key=lambda d: d['ratio'])


# ---- fit model on pooled data ----
model = smf.glm('ripple_count ~ theta_power', data=df, family=sm.families.Poisson()).fit()
print(model.summary())

x_range = np.linspace(df['theta_power'].min(), df['theta_power'].max(), 200)
pred = model.get_prediction(pd.DataFrame({'theta_power': x_range}))
pred_summary = pred.summary_frame(alpha=0.05)

bin_edges = np.percentile(df['theta_power'], np.linspace(0, 100, 11))
stats, _, _ = binned_statistic(df['theta_power'], df['ripple_count'], statistic='mean', bins=bin_edges)

fig, ax = plt.subplots()
colors = {a: c for a, c in zip(df['animal'].unique(), ['steelblue', 'darkorange', 'seagreen'])}
ax.scatter(bin_edges[:-1], stats, color='steelblue', s=30, zorder=5, label='Binned data (pooled)')

ax.plot(x_range, pred_summary['mean'], color='black', label='Fitted model (pooled)')
ax.fill_between(x_range, pred_summary['mean_ci_lower'], pred_summary['mean_ci_upper'],
                 alpha=0.2, color='gray', label='95% CI')
ax.set_xlim(0, 10)
ax.set_xlabel('Theta/Delta Power')
ax.set_ylabel('Ripple Count (per 2s window)')
ax.legend()
plt.show()

fig.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/theta_ripple.svg', transparent=True)


# ---- example low/high ratio trace plot ----
t = np.arange(win_samp) / fs
fig2, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(8, 5))
axes[0].plot(t, low_example['trace'], color='steelblue')
axes[0].set_title(f"Low θ/δ ({low_example['ratio']:.2f}) — {low_example['animal']} @ {low_example['time_sec']:.1f}s")
axes[1].plot(t, high_example['trace'], color='darkorange')
axes[1].set_title(f"High θ/δ ({high_example['ratio']:.2f}) — {high_example['animal']} @ {high_example['time_sec']:.1f}s")
axes[1].set_xlabel('Time (s)')
plt.tight_layout()
fig2.savefig(f'/media/ben3X/(E)HPC_Acute/Figures/theta_example_traces.svg', transparent=True)