from pathlib import Path
from atlaselectrophysiology.extract_files import extract_rmsmap

ap_file = Path('/media/ben4X/(H)GLUT1/Raw/650-5/650-5_g0/650-5_g0_imec0/650-5_g0_t0.imec0.ap.bin')
tmp = Path('/media/ben4X/(H)GLUT1/Processed/650-5/brain_alignment/ephys_alignment/lfp_tmp')
tmp.mkdir(exist_ok=True)

extract_rmsmap(ap_file, out_folder=tmp, spectra=True)