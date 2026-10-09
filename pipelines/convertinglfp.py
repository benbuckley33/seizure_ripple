
import sys
sys.path.append('/home/ben/Documents')
from ripseiz.functions.convert_to_lfp import convert_to_lfp

file_path_list = ['/media/ben4X/(F)GLUT1/Raw/658-1_g0/658-1_g0_imec0/658-1_g0_t0.imec0.ap.bin',
                  '/media/ben4X/(F)GLUT1/Raw/650-5_g0/650-5_g0_imec0/650-5_g0_t0.imec0.ap.bin',
                  '/media/ben4X/(F)GLUT1/Raw/657-5/mouse3_guzel_g0_imec0/mouse3_guzel_g0_t0.imec0.ap.bin']
final_filepath_list = [ '/media/ben4X/(F)GLUT1/Processed/658-1',
                       '/media/ben4X/(F)GLUT1/Processed/650-5',
                       '/media/ben4X/(F)GLUT1/Processed/657-5'
]
files = zip(file_path_list, final_filepath_list)

for s,e in files:
    print(f'Converting {s}')
    convert_to_lfp(s, e, n_channels = 384, apply_notch = False, apply_car = False)

