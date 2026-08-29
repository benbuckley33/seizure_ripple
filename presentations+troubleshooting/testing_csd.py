import numpy as np
import matplotlib.pyplot as plt

n_channels = 60
n_time = 500
chan_dist = 15

# construct a known CSD ground truth: a sink/source dipole that appears mid-window
true_csd = np.zeros((n_time, n_channels))
depth = np.arange(n_channels)
sink_center = 30
source_center = 35
for t in range(200, 300):  # dipole active only in this time window
    amp = np.sin((t - 200) / 100 * np.pi)  # smooth on/off envelope
    true_csd[t, :] += -amp * np.exp(-0.5 * ((depth - sink_center) / 3) ** 2)
    true_csd[t, :] += amp * np.exp(-0.5 * ((depth - source_center) / 3) ** 2)

# invert: given true_csd, solve for the LFP that would produce it
# csd = -d2V/dx2 / dx^2  =>  d2V/dx2 = -csd * dx^2
# integrate twice (cumsum twice) as a quick synthetic-LFP generator
d2V = -true_csd * chan_dist**2
dV = np.cumsum(d2V, axis=1)
synthetic_lfp = np.cumsum(dV, axis=1)
synthetic_lfp += np.random.normal(0, 0.01 * np.nanstd(synthetic_lfp), synthetic_lfp.shape)  # small noise

# now run YOUR exact CSD code on synthetic_lfp
recovered_csd = np.full_like(synthetic_lfp, np.nan)
for i in range(1, synthetic_lfp.shape[1] - 1):
    recovered_csd[:, i] = -(synthetic_lfp[:, i-1] - 2*synthetic_lfp[:, i] + synthetic_lfp[:, i+1]) / chan_dist**2

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
lim = np.nanpercentile(np.abs(true_csd), 99)
ax[0].imshow(true_csd.T, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
ax[0].set_title('Ground truth CSD')
ax[1].imshow(recovered_csd.T, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
ax[1].set_title('Recovered CSD (your algorithm)')
plt.tight_layout()
plt.show()