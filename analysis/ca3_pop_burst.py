import numpy as np 
import pandas as pd 
import json
import matplotlib.pyplot as plt
#=================================================================================================
#Load in data
#=================================================================================================
base = '/media/ben4X/(E)HPC_Acute/Processed/E023'
spikes_fs = 30000
window_ms = 20
window_30k = window_ms * 30
buffer_windows = 100
seiz_buffer_windows = 50
seiz_bin_30k = 20 * 30

spikes = np.load(f'{base}/spike_sorting/final_spikes/spikes.npy', allow_pickle=True).item()
info = pd.read_csv(f'{base}/spike_sorting/kilosort_output/E023_real/sorter_output/cluster_info.tsv', sep='\t')
seizure_file = np.load(f'{base}/seizures.npy', allow_pickle=True).item()
ripples = np.load(f'{base}/ripples.npy', allow_pickle=True)
with open(f'{base}/brain_alignment/channel_locations.json') as f:
    chan_loc = json.load(f)

unit_channel = dict(zip(info['cluster_id'], info['ch']))
unit_region = {k: chan_loc[f'channel_{unit_channel[k]}']['brain_region'] for k in spikes}
ca3_units = [k for k, r in unit_region.items() if r.startswith('CA3')]
ca3_spikes = {k: spikes[k] for k in ca3_units} 
mask = np.isin(seizure_file['class'], [1])
seizure_start = seizure_file['start_sec'][mask]
seizure_end = seizure_file['end_sec'][mask]

#=================================================================================================
#CA3 Ripple PSTH
#=================================================================================================
rip_hist = []
rips = ripples[:, :2]
offsets = (np.arange(-buffer_windows, buffer_windows + 2) - 0.5) * window_30k
for s,e in rips:
    mid = (e + s) // 2
    mid_30k = mid * 30
    edges = mid_30k + offsets
    unit_array = []
    for k in ca3_spikes:
        counts = np.histogram(ca3_spikes[k], bins = edges)[0]
        unit_array.append(counts)
    rip_hist.append(np.array(unit_array))
rip_hist = np.array(rip_hist)
pct = (rip_hist > 0).mean(axis = 1) * 100
mean_pct = pct.mean(axis = 0)
x = np.arange(-buffer_windows, buffer_windows  + 1) * window_ms

fig, ax = plt.subplots()
plt.bar(x, mean_pct, width = window_ms)
plt.ylim(15,30)
plt.show()
#=================================================================================================
#CA3 Seizure PSTH
#=================================================================================================
seizure_len = []
seiz_hist = []
seiz_offsets = np.arange(-3 * spikes_fs, 6 * spikes_fs + seiz_bin_30k, seiz_bin_30k)
for s,e in zip(seizure_start,seizure_end):
    seizure_len.append(e-s)
    seiz_start_30k = s * spikes_fs
    edges = seiz_start_30k + seiz_offsets
    unit_array = []
    for k in ca3_spikes:
        counts = np.histogram(ca3_spikes[k], bins = edges)[0]
        unit_array.append(counts)
    seiz_hist.append(np.array(unit_array))
seiz_hist = np.array(seiz_hist)
seiz_pct = (seiz_hist > 0).mean(axis = 1) * 100
seiz_mean_pct = seiz_pct.mean(axis = 0)
x_seiz = (seiz_offsets[:-1] + seiz_bin_30k / 2) / spikes_fs   
mean_seiz_len = np.mean(seizure_len)


fig, ax = plt.subplots()
ax.bar(x_seiz, seiz_mean_pct, width = seiz_bin_30k / spikes_fs)
ax.axvline(mean_seiz_len, color = 'k', linestyle='--')
ax.axvline(mean_seiz_len, color = 'r', linestyle='--')
plt.show()
#=================================================================================================
#Distribution comparison
#=================================================================================================
window = (x>= -200) & (x<= 0)
print(window.shape)
peak_idx = np.where(window)[0][np.argmax(mean_pct[window])]
print(x[peak_idx])
ca3_peak = rip_hist[:,:, peak_idx]
ca3_fraction = (ca3_peak > 0).mean(axis = 1)
print(ca3_fraction)

ca3_seiz_fraction = (seiz_hist > 0).mean(axis = 1)
fraction_list = []
for i, (s,e) in enumerate(zip(seizure_start, seizure_end)):
    bool_mask = (x_seiz > 0) & (x_seiz< (e-s))
    final_seiz_fraction = ca3_seiz_fraction[i, bool_mask]
    fraction_list.append(final_seiz_fraction)
fraction_list = np.concatenate(fraction_list)

n_units = len(ca3_spikes)
step = 1 / n_units
hist_edges = (np.arange(n_units + 2) - 0.5) * step
fig, ax = plt.subplots()
ax.hist(ca3_fraction, bins = hist_edges, weights = np.ones(len(ca3_fraction)) / len(ca3_fraction),
        alpha = 0.5, label = 'Ripple peak')
ax.hist(fraction_list, bins = hist_edges, weights = np.ones(len(fraction_list)) / len(fraction_list),
        alpha = 0.5, label = 'Seizure bins')
ax.set_xlabel('Fraction of CA3 units active (20 ms bin)')
ax.set_ylabel('Fraction of events')
ax.legend()
plt.show()

ripple_median = np.median(ca3_fraction)
frac_exceeding = np.mean(fraction_list > ripple_median)
print(f'Ripple median: {ripple_median:.2f}')
print(f'Fraction of seizure bins above ripple median: {frac_exceeding:.3f}')
#=================================================================================================
#Distribution comparison 2
#=================================================================================================
pre_mask = x_seiz < 0
ca3_preictal_fraction = ca3_seiz_fraction[:, pre_mask]
print(ca3_preictal_fraction.shape)
perc = np.percentile(ca3_preictal_fraction, 65)
print(perc)

from numpy.lib.stride_tricks import sliding_window_view as swv

thr = 0.2 - 1e-9                                   # >= 5 of 25 units
rip_frac = (rip_hist > 0).mean(axis=1)
rip_win_idx = np.where((x >= -100) & (x <= 100))[0]   # 11 bins

# ripples: does the window contain 3 contiguous bins >= thr?
rip_hit = (swv(rip_frac[:, rip_win_idx], 3, axis=1).min(axis=2) >= thr).any(axis=1)

# seizures: same test on every 11-bin window inside each seizure
sz_hit = []
for i, (s, e) in enumerate(zip(seizure_start, seizure_end)):
    row = ca3_seiz_fraction[i, (x_seiz > 0) & (x_seiz < e - s)]
    if len(row) < 11: continue
    run_start = swv(row, 3).min(axis=1) >= thr     # True where a 3-bin run begins
    sz_hit.append(swv(run_start, 9).any(axis=1))   # window holds 9 possible run starts

print('ripples:', rip_hit.mean())
print('seizures:', np.concatenate(sz_hit).mean())
print('per-seizure:', [round(h.mean(), 2) for h in sz_hit])

def window_hits(mask_fn):
    out = []
    for i, (s, e) in enumerate(zip(seizure_start, seizure_end)):
        row = ca3_seiz_fraction[i, mask_fn(s, e)]
        run_start = swv(row, 3).min(axis=1) >= thr
        out.append(swv(run_start, 9).any(axis=1).mean())
    return np.array(out)

sz  = window_hits(lambda s, e: (x_seiz > 0) & (x_seiz < e - s))
pre = window_hits(lambda s, e: x_seiz < 0)
print(np.mean(sz), np.mean(pre), np.mean(rip_hit))

from scipy.stats import wilcoxon
print(wilcoxon(sz, pre))
print((sz < pre).sum(), 'of', len(sz), 'seizures lower than their own preictal')

from scipy.stats import wilcoxon

p = wilcoxon(sz, pre).pvalue

fig, ax = plt.subplots(figsize=(4, 5))
for b, d in zip(pre, sz):
    ax.plot([0, 1], [b, d], color='gray', alpha=0.6, marker='o')
ax.plot([0, 1], [np.mean(pre), np.mean(sz)], color='k', lw=3, marker='o')   # group mean
ax.axhline(np.mean(rip_hit), color='r', linestyle='--', label='Ripple windows')

ax.set_xticks([0, 1])
ax.set_xticklabels(['Before seizure', 'During seizure'])
ax.set_xlim(-0.3, 1.3)
ax.set_ylabel('Proportion of windows with sustained CA3 burst')
ax.set_title(f'Wilcoxon p = {p:.3f}')
ax.legend()
plt.show()

from scipy.stats import wilcoxon

for k in [4, 5, 6]:
    thr = k / n_units - 1e-9          # window_hits reads this global
    sz  = window_hits(lambda s, e: (x_seiz > 0) & (x_seiz < e - s))
    pre = window_hits(lambda s, e: x_seiz < 0)
    p = wilcoxon(sz, pre).pvalue
    print(f'>= {k} units: seizure {sz.mean():.2f}  before {pre.mean():.2f}  '
          f'{(sz < pre).sum()}/15 lower  p = {p:.3f}')

from scipy.stats import wilcoxon

pop_counts = seiz_hist.sum(axis = 1)    # (n_seizures, n_bins): spikes per 20 ms bin, all units pooled

during, before = [], []
for i, (s, e) in enumerate(zip(seizure_start, seizure_end)):
    during.append(pop_counts[i, (x_seiz > 0) & (x_seiz < e - s)].mean())
    before.append(pop_counts[i, x_seiz < 0].mean())
during, before = np.array(during), np.array(before)

print('mean spikes/bin  before:', before.mean().round(2), ' during:', during.mean().round(2))
print((during < before).sum(), 'of', len(during), 'seizures lower than their own before')
print(wilcoxon(during, before))

rate_before = before / (0.02 * n_units)   # Hz per unit
rate_during = during / (0.02 * n_units)
p = wilcoxon(rate_during, rate_before).pvalue

fig, ax = plt.subplots(figsize=(4, 5))
for b, d in zip(rate_before, rate_during):
    ax.plot([0, 1], [b, d], color='gray', alpha=0.6, marker='o')
ax.plot([0, 1], [rate_before.mean(), rate_during.mean()], color='k', lw=3, marker='o')

ax.set_xticks([0, 1])
ax.set_xticklabels(['Before seizure', 'During seizure'])
ax.set_xlim(-0.3, 1.3)
ax.set_ylabel('CA3 firing rate (Hz per unit)')
ax.set_title(f'n = {len(rate_before)} seizures, Wilcoxon p = {p:.3f}')
plt.tight_layout()
plt.show()

from scipy.stats import wilcoxon

q = 90   # try 75 and 95 as well

tail_during, tail_before = [], []
for i, (s, e) in enumerate(zip(seizure_start, seizure_end)):
    tail_during.append(np.percentile(ca3_seiz_fraction[i, (x_seiz > 0) & (x_seiz < e - s)], q))
    tail_before.append(np.percentile(ca3_seiz_fraction[i, x_seiz < 0], q))
tail_during, tail_before = np.array(tail_during), np.array(tail_before)

p = wilcoxon(tail_during, tail_before).pvalue
print('before:', tail_before.mean().round(3), ' during:', tail_during.mean().round(3))
print((tail_during < tail_before).sum(), 'of', len(tail_during), 'lower during.  p =', round(p, 3))

fig, ax = plt.subplots(figsize=(4, 5))
for b, d in zip(tail_before, tail_during):
    ax.plot([0, 1], [b, d], color='gray', alpha=0.6, marker='o')
ax.plot([0, 1], [tail_before.mean(), tail_during.mean()], color='k', lw=3, marker='o')
ax.set_xticks([0, 1])
ax.set_xticklabels(['Before seizure', 'During seizure'])
ax.set_xlim(-0.3, 1.3)
ax.set_ylabel(f'{q}th percentile of fraction CA3 active (20 ms bins)')
ax.set_title(f'n = {len(tail_before)} seizures, Wilcoxon p = {p:.3f}')
plt.tight_layout()
plt.show()