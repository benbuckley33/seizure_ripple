from pathlib import Path
from atlaselectrophysiology.extract_files import extract_data
import numpy as np
import json
from iblatlas.atlas import AllenAtlas

#===============================================================================================
#Altering Kilosort files
#===============================================================================================
# Path to KS2 output
ks_path = Path(r'/media/ben4X/(H)GLUT1/Processed/658-1/spike_sorting/kilosort_output/658-1/sorter_output')
# Path to raw ephys data
ephys_path = Path(r'/media/ben4X/(H)GLUT1/Raw/658-1/658-1_g0/658-1_g0_imec0')
#brain_reg specific path
brainreg_path = Path(r'/media/ben4X/(H)GLUT1/Processed/658-1/brain_alignment/brain_reg/segmentation/atlas_space/tracks/track_0.npy') 

#brain_reg_general_path
output_path = Path(r'/media/ben4X/(H)GLUT1/Processed/658-1/brain_alignment/brain_reg/segmentation/atlas_space/tracks')
# Save path
out_path = Path(r'/media/ben4X/(H)GLUT1/Processed/658-1/brain_alignment/ephys_alignment')


extract_data(ks_path, ephys_path, out_path)



#===============================================================================================
#Changing CCF > Bregma based coordinates
#===============================================================================================
brain_res = 10
atlas = AllenAtlas(brain_res)


# Load in coordinates of track in CCF space (order - apdvml, origin - top, left, front voxel
xyz_apdvml = np.load(brainreg_path)
# Convert to IBL space (order - mlapdv, origin - bregma)
xyz_mlapdv = atlas.ccf2xyz(xyz_apdvml, ccf_order='apdvml') * 1e6
xyz_picks = {'xyz_picks': xyz_mlapdv.tolist()}

# Path to save the data (same folder as where you have all the data)

with open(Path(output_path, 'xyz_picks.json'), "w") as f:
    json.dump(xyz_picks, f, indent=2)

for out in [output_path, out_path]:
    with open(Path(out, 'xyz_picks.json'), "w") as f:
        json.dump(xyz_picks, f, indent=2)