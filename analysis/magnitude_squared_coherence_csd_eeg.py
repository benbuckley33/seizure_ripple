import numpy as np
import sys
sys.path.append('/home/ben/Documents/ripseiz')
from functions.get_csd import get_csd
from scipy.signal.windows import hann
import matplotlib.pyplot as plt

#==========================================================================
#Load in + parameters
#==========================================================================
seizure_file = np.load(f'/media/ben4X/(E)HPC_Acute/Processed/E023/seizures.npy', allow_pickle = True).item()
mask= np.isin(seizure_file['class'],[1])
seizures = list(zip(seizure_file['start_sec'][mask], seizure_file['end_sec'][mask]))
file_path = '/media/ben4X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'

csd_chs = [83,122,137]
depth_chs = list(range(62, 190, 2))
all_chs = sorted(set(csd_chs) | set(depth_chs))
s1_ch = 300
csd_traces = {ch: [] for ch in all_chs}
eeg_traces = []
bootstrap_repeats = 1000
#==========================================================================
#Compute CSD in seizure windows
#==========================================================================
for s,e in seizures:
    mid = (s + e) / 2
    pad = (e - s) / 2
    csd_all, _, avg_lfp, _ = get_csd(file_path, time = mid, padding = pad, channels = [0,384], bad_channels = [])
    for ch in all_chs:
        csd_traces[ch].append(csd_all[:, ch // 2])
    eeg_traces.append(avg_lfp[:, s1_ch // 2])
#==========================================================================
#Magnitude squared coherence functions
#==========================================================================
def window_ffts(x_list, y_list, nperseg=500, overlap=0.5):
    step = int(nperseg * (1 - overlap))      
    win = hann(nperseg)
    Xs, Ys, sid = [], [], []
    for i, (x, y) in enumerate(zip(x_list, y_list)):
        n = min(len(x), len(y))
        x, y = np.asarray(x[:n], float), np.asarray(y[:n], float)
        for s in range(0, n - nperseg + 1, step):
            xs = x[s:s+nperseg]; ys = y[s:s+nperseg]
            Xs.append(np.fft.rfft((xs - xs.mean()) * win))
            Ys.append(np.fft.rfft((ys - ys.mean()) * win))
            sid.append(i)                    
    Xs, Ys, sid = np.array(Xs), np.array(Ys), np.array(sid)
    w = 1.0 / np.bincount(sid)[sid]
    return Xs, Ys, sid, w        

def coh_from_ffts(X, Y, w):
    wsum = w.sum()
    Sxy = (w[:, None] * X * np.conj(Y)).sum(0) / wsum
    Sxx = (w[:, None] * np.abs(X)**2).sum(0) / wsum
    Syy = (w[:, None] * np.abs(Y)**2).sum(0) / wsum
    return np.abs(Sxy)**2 / (Sxx * Syy), Sxy, Sxx, Syy

def shuffle_null(X, Y, sid, w, n_perm=1000, seed=0):
    rng = np.random.default_rng(seed)
    null = np.zeros((n_perm, X.shape[1]))
    others = {i: np.where(sid != i)[0] for i in np.unique(sid)}   
    for p in range(n_perm):
        perm = np.empty(len(sid), dtype=int)
        for i, cand in others.items():
            mine = sid == i
            perm[mine] = rng.choice(cand, size=mine.sum())        
        null[p] = coh_from_ffts(X, Y[perm], w)[0]
    return null

#==========================================================================
#Call functions + graph
#==========================================================================
for ch in csd_chs:
    freqs = np.fft.rfftfreq(500, 1/1000)
    Xs, Ys, sid, w = window_ffts(csd_traces[ch], eeg_traces)
    coh, Sxy, Sxx, Syy = coh_from_ffts(Xs, Ys, w)
    null = shuffle_null(Xs, Ys, sid, w)
    thr_95 = np.percentile(null, 95, axis=0)               
    p_val = (1 + (null >= coh).sum(0)) / (1 + len(null))   
    rng = np.random.default_rng(0)
    ids = np.unique(sid)
   
    boot_list = []
    for x in range(bootstrap_repeats):
        pick = rng.choice(ids, size=len(ids), replace=True)
        rows_list = []
        for p in pick:
            rows_list.append(np.where(p == sid)[0])
        ww = []
        for r in rows_list:
            ww.append(np.full(len(r), 1 / len(r)))
        rows = np.concatenate(rows_list)
        ww = np.concatenate(ww)
        print(len(rows), len(ww))
        coh_boot = coh_from_ffts(Xs[rows], Ys[rows], ww)[0]
        boot_list.append(coh_boot)

    low, high = np.percentile(boot_list, [2.5, 97.5], axis = 0)

    fig, ax1 = plt.subplots(1, 1, figsize=(7, 4), sharex=True)
    ax1.plot(freqs, coh)
    ax1.plot(freqs, thr_95, color = 'k', lw= 0.8)
    ax1.fill_between(freqs, low, high, alpha = 0.3)
    ax1.set_ylabel('Coherence')
    ax1.set_xlabel('Frequency (Hz)')
    ax1.set_xlim(0,100)
    ax1.set_ylim(0,1)

    plt.savefig(f'/media/ben4X/(E)HPC_Acute/Figures/E023/{ch}_coherence.svg', transparent = True)
#==========================================================================
#Depth plot
#==========================================================================

freqs = np.fft.rfftfreq(500, 1/1000)
band = (freqs >=4) & (freqs <= 8)
obs = {}
null_thr = {}
boot_ci = {}
for ch in depth_chs:
    Xs, Ys, sid, w = window_ffts(csd_traces[ch], eeg_traces)
    coh, Sxy, Sxx, Syy = coh_from_ffts(Xs, Ys, w)
    null = shuffle_null(Xs, Ys, sid, w)
    obs[ch] = coh[band].mean()
    null_thr[ch] = np.percentile(null[:, band].mean(axis=1), 95) 
    rng = np.random.default_rng(0)
    ids = np.unique(sid)
    boot_list = []
    for x in range(bootstrap_repeats):
        pick = rng.choice(ids, size=len(ids), replace=True)
        rows_list = []
        for p in pick:
            rows_list.append(np.where(p == sid)[0])
        ww = []
        for r in rows_list:
            ww.append(np.full(len(r), 1 / len(r)))
        rows = np.concatenate(rows_list)
        ww = np.concatenate(ww)
        print(len(rows), len(ww))
        coh_boot = coh_from_ffts(Xs[rows], Ys[rows], ww)[0]
        boot_list.append(coh_boot[band].mean())
    boot_ci[ch] = np.percentile(boot_list, [2.5, 97.5])
obs_arr = np.array([obs[ch] for ch in depth_chs])
thr_arr = np.array([null_thr[ch] for ch in depth_chs])
lo_arr  = np.array([boot_ci[ch][0] for ch in depth_chs])
hi_arr  = np.array([boot_ci[ch][1] for ch in depth_chs])
fig, ax = plt.subplots(figsize=(3, 6))
ax.plot(obs_arr, depth_chs)
ax.fill_betweenx(depth_chs, lo_arr, hi_arr, alpha=0.3)
ax.plot(thr_arr, depth_chs, 'k--', lw=0.8)
ax.set_xlabel('Mean 4-8 Hz coherence')
ax.set_ylabel('Channel')
plt.savefig(f'/media/ben4X/(E)HPC_Acute/Figures/E086/coherence_depth.svg', transparent = True)