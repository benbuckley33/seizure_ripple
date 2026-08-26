#I think this is the functional version of the spike sorting code.

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import matplotlib.pyplot as plt
import spikeinterface as si  
import spikeinterface.extractors as se
import spikeinterface.preprocessing as spre
import spikeinterface.sorters as ss
import spikeinterface.postprocessing as spost
import spikeinterface.widgets as sw
from spikeinterface.exporters import export_to_phy
import spikeinterface.qualitymetrics as sqm
import numpy as np
import subprocess
import sys
# ==================================================================================================================
# 1. Load recording
probe = "/media/ben3X/SPIKE_SORTING/MS/catgt_output/catgt_ms9_karpov2_g0"
recording = se.read_spikeglx(probe, stream_id='imec0.ap')

# ==================================================================================================================
# 2. Preprocessing
rec_filt = spre.bandpass_filter(recording, freq_min = 300, freq_max = 6000)

preprocessed_folder = '/media/ben3X/SPIKE_SORTING/MS/preprocessing/ms9_karpov2'
print("Saving preprocessed recording")
rec_filt.save(folder=preprocessed_folder, n_jobs=10, chunk_duration='20s', progress_bar=True)
print(f'Preprocessed data saved to {preprocessed_folder}')

# ==================================================================================================================
# 3. Spike sorting
print("Spike sorting starting")

sorting_script = f"""
import spikeinterface as si
import spikeinterface.sorters as ss

rec_saved = si.load('{preprocessed_folder}')

sorting = ss.run_sorter(
    'kilosort4',
    recording=rec_saved,
    folder='/media/ben3X/SPIKE_SORTING/MS/kilosort_output/ms9_karpov2',
    verbose=True,
    do_correction=True,
    torch_device='cuda',
    n_jobs=1,
    batch_size=60000,
    do_CAR=False
)
print("Kilosort4 sorting complete!")
"""

with open('/tmp/run_kilosort_ms_rec1.py', 'w') as f:
    f.write(sorting_script)

result = subprocess.run([sys.executable, '/tmp/run_kilosort_ms_rec1.py'])

if result.returncode != 0:
    raise RuntimeError("Kilosort4 failed!")

print("Kilosort4 completed successfully")

# ==================================================================================================================
# 4. Load results and compute metrics
rec_saved = si.load(preprocessed_folder)
sorting_KS4 = se.read_kilosort('/media/ben3X/SPIKE_SORTING/MS/kilosort_output/ms9_karpov2/sorter_output')
sorting_analyzer = si.create_sorting_analyzer(sorting_KS4, rec_saved, 
                                              folder='/media/ben3X/SPIKE_SORTING/MS/kilosort_output/ms9_karpov2_real_analyzer', 
                                              overwrite=True)

sorting_analyzer.compute(['random_spikes', 'waveforms','templates', 'spike_amplitudes'], n_jobs=10)
sorting_analyzer.compute(['principal_components'], n_jobs = 10)
sorting_analyzer.compute(['noise_levels', 'spike_locations'], n_jobs = 10)
sorting_analyzer.compute(['quality_metrics'], n_jobs = 6)

quality_metrics = sorting_analyzer.get_extension('quality_metrics').get_data()

drift_ptps, drift_stds, drift_mads = sqm.compute_drift_metrics(
    sorting_analyzer=sorting_analyzer,
    interval_s=60
)

quality_metrics['drift_ptp'] = quality_metrics.index.map(drift_ptps)
quality_metrics['drift_std'] = quality_metrics.index.map(drift_stds)
quality_metrics['drift_mad'] = quality_metrics.index.map(drift_mads)

rule = 'isi_violations_ratio < 0.05 & snr > 2'
good_metrics = quality_metrics.query(rule)
curated_unit_ids = list(good_metrics.index)
print(f'Good units: {len(curated_unit_ids)}')

curated_analyzer = sorting_analyzer.select_units(curated_unit_ids)
export_to_phy(curated_analyzer, output_folder='/media/ben3X/SPIKE_SORTING/MS/phy/ms9_karpov2')

print(f"Median probe drift (ptp): {np.median(list(drift_ptps.values())):.2f} um")
print(f"Mean probe drift (ptp): {np.mean(list(drift_ptps.values())):.2f} um")
print("Spike sorting successful!")