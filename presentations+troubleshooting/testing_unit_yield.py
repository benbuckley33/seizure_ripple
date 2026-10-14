import numpy as np

phy_spikes = '/media/ben4X/(H)GLUT1/Processed/spike_sorting/final_spikes/spikes.npy'
kilosort_spikes = '/media/ben4X/(H)GLUT1/Processed/E023/spike_sorting/final_spikes_permissive/spikes.npy'

phy = np.load(phy_spikes, allow_pickle=True)
phy = phy.item()
kilo = np.load(kilosort_spikes, allow_pickle=True)
kilo = kilo.item()

print(type(phy))
print(len(phy.keys()))

print(len(kilo.keys()))