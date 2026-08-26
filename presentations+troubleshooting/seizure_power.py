import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, resample
import statsmodels.api as sm


fs = 1000
animal_ids = ['E023', 'E075', 'E078']

paths = {'E023': '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.bin',
        'E075': '/media/ben3X/(E)HPC_Acute/Raw/E075/E075_real_g0/E075_real_g0_t0.obx0.obx.bin', 
        'E078': '/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_t0.obx0.obx.bin'}

#=====================================================================================================
#Filtering functions
#=====================================================================================================
def bandpass(lfp, lfreq, hfreq, filt_order):
    sos = butter(filt_order, [lfreq, hfreq], btype = 'bandpass', output = 'sos', fs = fs)
    return sosfiltfilt(sos, lfp, axis = 0)

def power(filt_lfp):
    hilb = hilbert(filt_lfp, axis = 0)
    envelope = np.abs(hilb)
    power = envelope ** 2
    return power
#=====================================================================================================
#Get seizure times
#=====================================================================================================

#=====================================================================================================
#Load eeg
#=====================================================================================================
n_channels = 13     
eeg_channel = 2       
orig_fs = 30303   
fs = 1000
def load_eeg(bin_path, n_channels, eeg_channel):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    target_samples = int(round(len(eeg) / (orig_fs / fs)))
    ds_eeg = resample(eeg, target_samples)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
    return ds_eeg


#=====================================================================================================
#
#=====================================================================================================
seiz_class = []
power_vals = []          # cortical OR hippocampal, your choice of channel/signal
seizure_dur = []
ripple_count = []

for animal in animal_ids:
    seizure_file = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/seizures.npy', allow_pickle = True).item()
    mask1, mask2= np.isin(seizure_file['class'], [1]), np.isin(seizure_file['class'], [2])
    class1_seizures = list(zip(seizure_file['start_sec'][mask1], seizure_file['end_sec'][mask1]))
    class2_seizures = list(zip(seizure_file['start_sec'][mask2], seizure_file['end_sec'][mask2]))
    seizure_classes = {
        'Class 1': class1_seizures,
        'Class 2': class2_seizures,
    }
    eeg = load_eeg(paths[animal], n_channels, eeg_channel)
    ripples = np.load(f'/media/ben3X/(E)HPC_Acute/Processed/{animal}/ripples.npy', allow_pickle=True)

for classes, seizures in seizure_classes.items():
    for i, (start, end) in enumerate(seizures):
        start_samp = int(start * fs)
        end_samp = int(end * fs)
        eeg_seizure = eeg[start_samp:end_samp]          # swap for hpc signal if different array
        swd = bandpass(eeg_seizure, 4, 7, 4)
        swd_power = np.mean(power(swd))

        n_ripples = sum(
            1 for (s, e, useless) in ripples
            if s > start_samp and s < end_samp
        )

        seiz_class.append(classes)
        power_vals.append(swd_power)
        seizure_dur.append(end - start)
        ripple_count.append(n_ripples)

seiz_class   = np.array(seiz_class)
power_vals   = np.array(power_vals)
seizure_dur  = np.array(seizure_dur)
ripple_count = np.array(ripple_count)

# ---- Poisson regression: does duration predict ripple count? ----
x = sm.add_constant(seizure_dur)
result = sm.GLM(ripple_count, x, family=sm.families.Poisson()).fit()
print(result.summary())

# ---- Plot: duration vs P(>=1 ripple) ----
fig, ax = plt.subplots()
jitter = np.random.uniform(-0.02, 0.02, size=len(ripple_count))
observed_occurred = (ripple_count > 0).astype(float)
ax.scatter(seizure_dur, observed_occurred + jitter, alpha=0.5, label='observed')

dur_range = np.linspace(seizure_dur.min(), seizure_dur.max(), 200)
x_pred = sm.add_constant(dur_range, has_constant='add')
lam_pred = result.predict(x_pred)
p_ripple = 1 - np.exp(-lam_pred)

ax.plot(dur_range, p_ripple, color='k', label='P(≥1 ripple)')
ax.set_xlabel('Seizure duration (s)')
ax.set_ylabel('P(ripple)')
ax.legend()
plt.show()

# ---- Plot: duration vs predicted ripple count ----
fig2, ax2 = plt.subplots()
ax2.plot(dur_range, lam_pred, color='k')
ax2.scatter(seizure_dur, ripple_count, alpha=0.5)
ax2.set_xlabel('Seizure duration (s)')
ax2.set_ylabel('Ripple count')
plt.show()







# # ---- Poisson regression with duration offset ----
# x = sm.add_constant(power_vals)
# offset = np.log(seizure_dur)  # duration in seconds; avoids log(0) as long as no zero-length seizures
# result = sm.GLM(ripple_count, x, family=sm.families.Poisson(), offset=offset).fit()
# print(result.summary())

# # ---- Plot: power vs P(>=1 ripple), derived from the fitted rate ----
# fig, ax = plt.subplots()
# jitter = np.random.uniform(-0.02, 0.02, size=len(ripple_count))
# observed_occurred = (ripple_count > 0).astype(float)
# ax.scatter(power_vals, observed_occurred + jitter, alpha=0.5, label='observed')

# power_range = np.linspace(power_vals.min(), power_vals.max(), 200)
# mean_dur = seizure_dur.mean()  # or pick a representative duration
# x_pred = sm.add_constant(power_range, has_constant='add')
# lam_pred = result.predict(x_pred, offset=np.full(len(power_range), np.log(mean_dur)))
# p_ripple = 1 - np.exp(-lam_pred)

# ax.plot(power_range, p_ripple, color='k', label=f'P(≥1 ripple), duration={mean_dur:.1f}s')
# ax.set_xlabel('Power')
# ax.set_ylabel('P(ripple)')
# ax.legend()
# plt.show()

# # ---- Plot: power vs predicted ripple rate (ripples/sec) ----
# fig2, ax2 = plt.subplots()
# rate_per_sec = lam_pred / mean_dur
# ax2.plot(power_range, rate_per_sec, color='k')
# ax2.scatter(power_vals, ripple_count / seizure_dur, alpha=0.5)
# ax2.set_xlabel('Power')
# ax2.set_ylabel('Ripples / sec')
# plt.show()