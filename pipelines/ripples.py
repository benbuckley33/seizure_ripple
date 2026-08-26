import sys
sys.path.append('/home/ben/Documents')
from sleizure.functions.get_ripples import get_ripples
import numpy as np


data = '/media/ben3X/(E)HPC_Acute/Processed/E078/E078_lfp.npy'
hip_ch = [130, 160]
base_save_path = '/media/ben3X/(E)HPC_Acute'
animal = 'E078'
n_channels = 384

get_ripples(data,
            hip_ch,
            base_save_path,
            animal,
            n_channels)
