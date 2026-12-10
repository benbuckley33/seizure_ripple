import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.convert_to_lfp import convert_to_lfp

file_path_list = ['/media/ben4X/(E)HPC_Acute/Raw/E086/E086_g0/E086_g0_imec0/E086_g0_t0.imec0.ap.bin']
final_filepath_list = [ '/media/ben4X/(E)HPC_Acute/Processed/E086_lfp.npy']
files = zip(file_path_list, final_filepath_list)

for s,e in files:
    print(f'Converting {s}')
    convert_to_lfp(s, e, n_channels = 384, apply_notch = True, apply_car = True)

