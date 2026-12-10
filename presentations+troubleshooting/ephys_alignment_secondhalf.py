from pathlib import Path
import numpy as np
import json
from iblatlas.atlas import AllenAtlas

atlas = AllenAtlas(10)

tracks = Path('/media/ben4X/Ben_Imaging/E078E078_reg/segmentation/atlas_space/tracks')
xyz_apdvml = np.load(tracks / 'track_0.npy')
xyz_mlapdv = atlas.ccf2xyz(xyz_apdvml, ccf_order='apdvml') * 1e6
xyz_picks = {'xyz_picks': xyz_mlapdv.tolist()}

# save next to the track AND in the probe folder the GUI will load
for out in [tracks, Path('/media/ben4X/(E)HPC_Acute/Processed/E078')]:
    with open(out / 'xyz_picks.json', 'w') as f:
        json.dump(xyz_picks, f, indent=2)