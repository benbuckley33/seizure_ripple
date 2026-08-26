#I think this is an old version of the spike sorting code.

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
# # ==================================================================================================================
# # 1. Load recording
probe = "/media/ben3X/medial_septum/ms1_magnus/seizure_movement4_g0_imec0"
recording = se.read_spikeglx(probe, stream_id='imec0.ap')

# # ==================================================================================================================
# # 2. Preprocessing
rec_filt = spre.bandpass_filter(recording, freq_min=300, freq_max=6000)
rec_ref = spre.common_reference(rec_filt, reference='global')  
preprocessed_folder = '/media/ben2X/npx_data/preprocessed_data/ms/recording1'
print("Saving preprocessed recording")
rec_ref.save(folder=preprocessed_folder, n_jobs = 10, chunk_duration = '20s', progress_bar = True)
print(f'Preprocessed data saved to {preprocessed_folder}')

# Now load fresh
rec_saved = si.load_extractor(preprocessed_folder)
print(f'Recording loaded in')
print(f"Recording type: {type(rec_saved)}")

binary_file = rec_saved.get_binary_description()
print(f"Binary file info: {binary_file}")
 
# ==================================================================================================================
# 3. Sorting
sorting = ss.run_sorter(
    'kilosort4',
    recording=rec_saved,
    folder='/media/ben3X/apollo_chronic/kilosort_output/ms/recording1test',
    verbose=True,
    do_correction = True,
    torch_device = 'cuda',
    n_jobs = 1,
    batch_size = 60000,
    do_CAR = False,
    use_binary_file = True,
    delete_recording_dat = False
     )
#==================================================================================================================
#4. Compute metrics and apply QC
sorting_KS4 = se.read_kilosort('/media/ben3X/apollo_chronic/kilosort_output/ms/recording1test/sorter_output')
sorting_analyzer = si.create_sorting_analyzer(sorting_KS4,rec_saved, folder = '/media/ben3X/apollo_chronic/kilosort_output/ms/recording1test_analyzer', overwrite = True)
sorting_analyzer.compute(['waveforms', 'principal_components', 'noise_levels', 'random_spikes', 'templates', 'quality_metrics', 'spike_locations'], n_jobs = 10)
quality_metrics = sorting_analyzer.get_extension('quality_metrics').get_data()


drift_ptps, drift_stds, drift_mads = sqm.compute_drift_metrics(
    sorting_analyzer=sorting_analyzer,
    interval_s=60
)
quality_metrics['drift_ptp'] = quality_metrics.index.map(drift_ptps)
quality_metrics['drift_std'] = quality_metrics.index.map(drift_stds)
quality_metrics['drift_mad'] = quality_metrics.index.map(drift_mads)


rule = 'isi_violations_ratio < 0.1 & snr > 2'
good_metrics = quality_metrics.query(rule)
curated_unit_ids = list(good_metrics.index)
print(f'Good units: {len(curated_unit_ids)}')
curated_analyzer = sorting_analyzer.select_units(curated_unit_ids)
export_to_phy(curated_analyzer, output_folder = '/media/ben3X/ms/phy1')
print(f"Median probe drift (ptp): {np.median(list(drift_ptps.values())):.2f} um")
print(f"Mean probe drift (ptp): {np.mean(list(drift_ptps.values())):.2f} um")

print("Spike sorting successful!")
