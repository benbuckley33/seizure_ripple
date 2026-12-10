import numpy as np
from scipy.signal import resample
import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy.signal import decimate, butter, filtfilt
import scikit_posthocs as sp
import sys
sys.path.append('/home/ben/Documents/ripseiz/functions')
from eeg_to_volts import eeg_to_volts


#=================================================================================================
#Loading in data
#=================================================================================================
def load_eeg(bin_path, n_channels = 13, eeg_channel = 2, orig_fs = 30303, fs = 1000):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    target_samples = int(round(len(eeg) / (orig_fs / fs)))
    ds_eeg = resample(eeg, target_samples)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds_eeg

bin_path = '/media/ben4X/(G)Cholinergic_Tone/G079_DAY2_g0/G079_DAY2_g0_t0.obx0.obx.bin'
movement= np.load(f'/media/ben4X/(G)Cholinergic_Tone/G079_movement_day2.npy', allow_pickle = True) #samples at 10hz
iso_raw = load_eeg(bin_path, eeg_channel=5)
sig_raw = load_eeg(bin_path, eeg_channel=6)
seizure_file = '/media/ben4X/(G)Cholinergic_Tone/seizures.npy'

#=================================================================================================
#Seizure extraction
#=================================================================================================
seizure_file = np.load(f'/media/ben4X/(G)Cholinergic_Tone/seizures.npy', allow_pickle = True).item()
mask = np.isin(seizure_file['class'], [1])
seizure_start = seizure_file['start_sec'][mask]
seizure_end = seizure_file['end_sec'][mask]
window_sec = 3
window_samples = int(window_sec * 10) 
averages = []
for i in range(len(movement) - window_samples + 1):
    avg = np.mean(movement[i:i + window_samples])
    averages.append((avg, i))


buffer_sec = 5

def near_seizure(start_sec):
    end_sec = start_sec + window_sec
    return np.any((end_sec > seizure_start - buffer_sec) & (start_sec < seizure_end + buffer_sec)) 

averages_sec = [(avg, i / 10) for avg, i in averages if not near_seizure(i / 10)]
speeds = np.array([a for a, _ in averages_sec])
high_cut = np.percentile(speeds, 90)
low_cut = 1  #cm/s

speed_descending = sorted(averages_sec, reverse=True)
high_movement = [(a,t) for a, t in speed_descending if a >= high_cut]
low_movement = [(a,t) for a, t in averages_sec if a < low_cut]

def remove_overlap(candidates, min_sep = 5):
    kept = []
    for a,t in candidates:
        if all(abs(t-k) >= min_sep for k in kept):
            kept.append(t)
    return np.array(sorted(kept))

rng = np.random.default_rng(0)
high_times = remove_overlap(high_movement)
low_times = remove_overlap([low_movement[j] for j in rng.permutation(len(low_movement))])
#=================================================================================================
#AcH isobestic correction
#=================================================================================================
fs = 1000
# 1. Downsample to 50 Hz (anti-aliased) and gently low-pass
q = 20
sig = decimate(sig_raw, q, zero_phase=True)
iso = decimate(iso_raw, q, zero_phase=True)
fs_ds = fs / q
b, a = butter(2, 2.0 / (fs_ds / 2), btype="low")   # 2 Hz cutoff; raise if you need faster transients
sig, iso = filtfilt(b, a, sig), filtfilt(b, a, iso)
t = np.arange(len(sig)) / fs_ds                      # seconds

# 2. Fit 405 to 465, then dF/F (%)
slope, intercept = np.polyfit(iso, sig, 1)
fitted_iso = slope * iso + intercept
dff = 100 * (sig - fitted_iso) / fitted_iso
mark_times = [998.026, 1173.492]           
from scipy.signal import butter, sosfiltfilt

# --- Band-pass the ΔF/F (full trace) ---
low_hz, high_hz = 0.01, 10 
sos = butter(2, [low_hz, high_hz], btype="band", fs=fs_ds, output="sos")
dff_bp = sosfiltfilt(sos, dff)
# =============================================================================
# High and low movement periods
# =============================================================================
seizure_ach = []
low_ach = []
high_ach = []

for s,e in zip(seizure_start,seizure_end):
    avg_sig = np.mean(dff_bp[int(s * fs_ds):int(e * fs_ds)])
    seizure_ach.append(avg_sig)

for s in low_times:
    e = s + 3
    avg_sig = np.mean(dff_bp[int(s * fs_ds):int(e * fs_ds)])
    low_ach.append(avg_sig)

for s in high_times:
    e = s + 3
    avg_sig = np.mean(dff_bp[int(s * fs_ds):int(e * fs_ds)])
    high_ach.append(avg_sig)

from scipy.stats import kruskal

n = len(seizure_ach)
low_plot = rng.choice(low_ach, n, replace=False)
high_plot = rng.choice(high_ach, n, replace=False)

# --- boxplot with individual points ---
combined = [low_plot, high_plot, seizure_ach]
labels = ['Low movement', 'High movement', 'Seizure']
jitter_rng = np.random.default_rng(1)


kruskal_result = (kruskal(low_plot, high_plot, seizure_ach))
print(kruskal_result)
if kruskal_result.pvalue < 0.05:
    dunn = sp.posthoc_dunn(combined, p_adjust='holm')
    print(dunn)




fig, ax = plt.subplots()
ax.boxplot(combined, labels=labels, showfliers=False)

for i, d in enumerate(combined, start=1):
    x = jitter_rng.normal(i, 0.06, size=len(d))
    ax.scatter(x, d, s=15, alpha=0.7, zorder=3)

def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'

ymax = max(np.max(d) for d in combined)
yrange = ymax - min(np.min(d) for d in combined)
h = 0.05 * yrange
pairs = [(1, 2), (2, 3), (1, 3)]
for k, (a, b) in enumerate(pairs):
    y = ymax + h * (1 + 2.5 * k)
    ax.plot([a, a, b, b], [y, y + h * 0.5, y + h * 0.5, y], color='k', lw=0.8)
    ax.text((a + b) / 2, y + h * 0.5, stars(dunn.loc[a, b]),
            ha='center', va='bottom')

ax.set_title(f'Kruskal-Wallis p = {kruskal_result.pvalue:.3g}')
ax.set_ylabel('Mean dF/F (%)')


ax.set_ylabel('Mean dF/F (%)')
fig.savefig('/media/ben4X/(G)Cholinergic_Tone/G079.svg', transparent=True)
plt.show()



# =============================================================================
# Example seizure trace
# =============================================================================
eeg = load_eeg(bin_path, eeg_channel=4)
eeg = eeg_to_volts(eeg)
sos_eeg = butter(3, [1, 50], btype="band", fs=1000, output="sos")
eeg_bp = sosfiltfilt(sos_eeg, eeg)         
buffer_sec = 3
eeg_fs = 1000
dff_fs = 50
movement_fs = 10
from scipy.ndimage import gaussian_filter1d
movement_smooth = gaussian_filter1d(movement.astype(float), sigma=2)   

save_dir = '/media/ben4X/(G)Cholinergic_Tone/'
for i, (s, e) in enumerate(zip(seizure_start, seizure_end)):
    eeg_sample_s = int(s * eeg_fs)
    eeg_sample_e = int(e * eeg_fs)
    e0 = eeg_sample_s - (buffer_sec * eeg_fs)
    e1 = eeg_sample_e + (buffer_sec * eeg_fs)
    dff_sample_s = int(s * dff_fs)
    dff_sample_e = int(e * dff_fs)
    d0 = dff_sample_s - (buffer_sec * dff_fs)
    d1 = dff_sample_e + (buffer_sec * dff_fs)
    movement_sample_s = int(s * movement_fs)
    movement_sample_e = int(e * movement_fs)
    m0 = movement_sample_s - (buffer_sec * movement_fs)
    m1 = movement_sample_e + (buffer_sec * movement_fs)
    t_eeg = np.arange(e0,e1) / eeg_fs - s
    t_dff = np.arange(d0,d1) / dff_fs - s
    t_move = np.arange(m0,m1) / movement_fs - s
    fig, axes = plt.subplots(3,1, sharex= True)
    axes[0].plot(t_eeg, eeg_bp[e0:e1], lw=0.5)
    axes[0].set_ylabel('EEG (V)')
    axes[1].plot(t_dff, dff_bp[d0:d1])
    axes[1].set_ylabel('dF/F (%)')
    axes[2].plot(t_move, movement_smooth[m0:m1])
    axes[2].set_ylim(0,5)
    axes[2].set_ylabel('Speed (cm/s)')
    axes[2].set_xlabel('Time from seizure onset (s)')
    for ax in axes:
        ax.axvline(0, color='r', ls='--', lw=0.8)         # onset
        ax.axvline(e - s, color='k', ls='--', lw=0.8)     # offset
    plt.show()
    if input(f'Seizure {i} at {s:.1f}s - save? (y/n): ').strip().lower() == 'y':
        fig.savefig(f'{save_dir}G079_seizure_{i}.svg', transparent=True)
        print('saved')
    plt.close(fig)

    
