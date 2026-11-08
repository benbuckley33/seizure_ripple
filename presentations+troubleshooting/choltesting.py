import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample, decimate, butter, sosfiltfilt
from scipy.stats import mannwhitneyu

# ---------------- loading ----------------
def load_eeg(bin_path, n_channels=13, eeg_channel=2, orig_fs=30303, fs=1000):
    print(f"Loading {bin_path} (channel {eeg_channel}) ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r').reshape(-1, n_channels)
    x = data[:, eeg_channel].astype(np.float32)
    target = int(round(len(x) / (orig_fs / fs)))
    ds = resample(x, target)
    print(f"  {len(x)} samples ({len(x)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds

bin_path = '/media/ben4X/(G)Cholinergic_Tone/G079_DAY2_g0/G079_DAY2_g0_t0.obx0.obx.bin'
movement = np.load('/media/ben4X/(G)Cholinergic_Tone/G079_movement_day2.npy', allow_pickle=True)  # 10 Hz

iso_raw = load_eeg(bin_path, eeg_channel=5)
sig_raw = load_eeg(bin_path, eeg_channel=6)

# ---------------- preprocessing ----------------
fs = 1000
q = 20
fs_ds = fs / q   # 50 Hz

def to_dff(x_raw, slow_hz=0.01, fast_hz=2.0):
    x = decimate(x_raw, q, zero_phase=True)
    lp = sosfiltfilt(butter(2, fast_hz, 'low', fs=fs_ds, output='sos'), x)
    f0 = sosfiltfilt(butter(2, slow_hz, 'low', fs=fs_ds, output='sos'), x)  # slow baseline (bleaching)
    return 100 * (lp - f0) / f0

def correct(sig_r, iso_r):
    s, i = to_dff(sig_r), to_dff(iso_r)
    slope, icpt = np.polyfit(i, s, 1)
    return s - (slope * i + icpt), s, i, slope

dff_A, sA, iA, slopeA = correct(sig_raw, iso_raw)   # ch6 = signal, ch5 = iso
dff_B, sB, iB, slopeB = correct(iso_raw, sig_raw)   # swapped: ch5 = signal, ch6 = iso
n = min(len(dff_A), len(dff_B))
dff_A, dff_B, iA = dff_A[:n], dff_B[:n], iA[:n]
t = np.arange(n) / fs_ds
print(f"photometry length: {t[-1]/60:.1f} min | movement length: {len(movement)/10/60:.1f} min")

# ---------------- movement windows ----------------
mov = np.nan_to_num(movement.astype(float))
win = 30                                                   # 3 s at 10 Hz
roll = np.convolve(mov, np.ones(win) / win, mode='valid')  # mean speed of window starting at i
starts_s = np.arange(len(roll)) / 10

pre, post = 5, 8
tt = np.arange(-pre, post, 1 / fs_ds)

def pick(order, k=100, min_sep_s=15):
    chosen = []
    for i in order:
        s = starts_s[i]
        if s < pre + 1 or s + post + 1 > t[-1]: continue
        if all(abs(s - c) >= min_sep_s for c in chosen):
            chosen.append(s)
        if len(chosen) == k: break
    return np.array(chosen)

rng = np.random.default_rng(0)
high = pick(np.argsort(-roll), k=100)
low_pool = np.where(roll <= np.percentile(roll, 10))[0]
low = pick(rng.permutation(low_pool), k=len(high))
print(f"{len(high)} high windows (mean {np.mean([roll[int(s*10)] for s in high]):.2f} cm/s), "
      f"{len(low)} low windows (mean {np.mean([roll[int(s*10)] for s in low]):.2f} cm/s)")

def segs(x, times):
    out = []
    a, b = int(pre * fs_ds), int(post * fs_ds)
    for s in times:
        k = int(round(s * fs_ds))
        seg = x[k - a:k + b]
        if len(seg) == len(tt):
            out.append(seg - seg[:int(3 * fs_ds)].mean())   # baseline = first 3 s of pre period
    return np.array(out)

# ---------------- plot ----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a_, (name, x) in zip(ax, [('corrected dF/F (ch6=sig)', dff_A),
                              ('corrected dF/F (SWAPPED)', dff_B),
                              ('ch5 iso only', iA)]):
    sh, sl = segs(x, high), segs(x, low)
    for s, lab in [(sh, 'high speed'), (sl, 'low speed')]:
        m, se = s.mean(0), s.std(0) / np.sqrt(len(s))
        a_.plot(tt, m, label=lab)
        a_.fill_between(tt, m - se, m + se, alpha=0.25)
    w = (tt >= 0) & (tt < 3)
    eh, el = sh[:, w].mean(1), sl[:, w].mean(1)
    p = mannwhitneyu(eh, el).pvalue
    a_.set_title(f"{name}\nhigh {eh.mean():.2f}% vs low {el.mean():.2f}%, p={p:.3g}")
    a_.axvline(0, ls='--', c='k')
    a_.set_xlabel('time from window start (s)')
ax[0].set_ylabel('dF/F change (%)')
ax[0].legend()
plt.tight_layout()
plt.show()