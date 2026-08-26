
import sys
sys.path.append('/home/ben/Documents')
from sleizure.functions.convert_to_lfp import convert_to_lfp

filepath = '/media/ben3X/(E)HPC_Acute/Raw/E078/E078_g0/E078_g0_imec0/E078_g0_t0.imec0.ap.bin'
final_filepath = '/media/ben3X/(E)HPC_Acute/Processed/E078/E078_lfp.npy'

convert_to_lfp(filepath, final_filepath, n_channels = 384, apply_notch = False, apply_car = False)

