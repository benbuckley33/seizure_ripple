import matplotlib.pyplot as plt
import spikeinterface as si  
import spikeinterface.extractors as se
import spikeinterface.preprocessing as spre
import spikeinterface.sorters as ss
import spikeinterface.postprocessing as spost
import spikeinterface.widgets as sw


# Set parallel jobs
global_job_kwargs = dict(n_jobs=10, chunk_duration="20s")
si.set_global_job_kwargs(**global_job_kwargs)

# ==================================================================================================================
# 1. Load recording
probe = "/media/ben2X/npx_data/aaron_judge_99/real_11-1_recording3_g0/real_11-1_recording3_g0_imec0"
recording = se.read_spikeglx(probe, stream_id='imec0.ap')

# ==================================================================================================================
# 2. Preprocessing
rec_filt = spre.bandpass_filter(recording, freq_min=300, freq_max=6000)
rec_ref = spre.common_reference(rec_filt, reference='global')  
preprocessed_folder = '/media/ben2X/preprocessed_data/recording3_preprocessed'
print("Saving preprocessed recording")
rec_saved = rec_ref.save(folder=preprocessed_folder, n_jobs = 10, chunk_duration = '20s', progress_bar = True)
print(f'Preprocessed data saved to {preprocessed_folder}')
rec_saved = si.load_extractor(preprocessed_folder)
print(f'Recording loaded in')

# ==================================================================================================================
# 3. Sorting
sorting = ss.run_sorter(
    'kilosort4',
    recording=rec_saved,
    folder='/media/ben3X/apollo_chronic/kilosort_output/recording3a',
    verbose=True,
    do_correction = True,
    torch_device = 'cuda',
    n_jobs = 1,
    batch_size = 60000,
    )
# ==================================================================================================================
# 4. Compute metrics and apply QC
sorting_KS4 = si.read_numpy_sorting_folder('/media/ben3X/apollo_chronic/kilosort4_output')
sorting_analyzer = si.create_sorting_analyzer(sorting_KS4,recording)
sorting_analyzer.compute(['waveforms', 'principal_components', 'noise_levels', 'random_spikes', 'templates', 'quality_metrics'])
quality_metrics = sorting_analyzer.get_extension('quality_metrics').get_data()
rule = 'isi_violations_ratio < 0.5 & snr > 2'
good_metrics = quality_metrics.query(rule)
curated_unit_ids = list(good_metrics.index)
print(f'Good units: {len(curated_unit_ids)}')
curated_analyzer = sorting_analyzer.select_units(curated_unit_ids)
si.export_to_phy(curated_analyzer, output_folder = '/media/ben3X/apollo_chronic/phy')

print("Spike sorting successful!")
