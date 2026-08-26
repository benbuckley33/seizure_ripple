import scipy.io
import numpy as np

mat = scipy.io.loadmat('/media/ben3X/(C)LFP_Ripples/Raw/D010-C/20260504_realv22.mat')

data = mat['data']  # already 1 channel
samplerate = float(mat['samplerate'].squeeze())

scipy.io.savemat(
    '/media/ben3X/(C)LFP_Ripples/Raw/D010-C/20260504_fixed.mat',
    {'data': data, 'samplerate': np.array([samplerate])},
    format='5'  # v7 format, readable by MATLAB
)
print(f'Saved. Sample rate: {samplerate}Hz, samples: {data.shape[1]}')