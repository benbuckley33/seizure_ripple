import sys
import numpy as np
sys.path.append('/home/ben/Documents')
from sleizure.functions.ripple_seizure_plotting import ripple_seizure_plot


npx_lfp = '/media/ben3X/(E)HPC_Acute/Processed/E023/E023_lfp.npy'
ripple_times = '/media/ben3X/(E)HPC_Acute/Processed/E023/ripples.npy'
raw_cort = '/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.bin'
seizure_times = '/media/ben3X/(E)HPC_Acute/Processed/E023/seizures.npy'
hip_ch = [130,163]
save_path = '/media/ben3X/(E)HPC_Acute/Figures/E023/ripple_seizures.pdf'


ripple_seizure_plot(npx_lfp, ripple_times, raw_cort, seizure_times, hip_ch, save_path)