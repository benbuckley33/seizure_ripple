import os
import sys
import subprocess
import numpy as np
import spikeinterface as si
import spikeinterface.extractors as se
import spikeinterface.qualitymetrics as sqm
import spikeinterface.sorters as ss


from spikeinterface.exporters import export_to_phy

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
# ========================================================================
# Kilosort4 settings
# ========================================================================
BATCH_SIZE      = 60000
DO_CAR          = False
DO_CORRECTION   = True
N_JOBS_SORT     = 1
N_JOBS_METRICS  = 6
CURATION_RULE   = 'isi_violations_ratio < 0.5 & snr > 2'
# ========================================================================
# Bash arguments and paths
# ========================================================================
if len(sys.argv) != 4:
    print(f'Error: 3 arguments not passed (experiment, animal, and run name)')
    sys.exit(1)

experiment = sys.argv[1]
animal = sys.argv[2]
run_name = sys.argv[3]

base_path = f'/media/ben3X/{experiment}/Processed/{animal}/spike_sorting'
preproc_path = f'{base_path}/preprocessing/{run_name}'
kilosort_path = f'{base_path}/kilosort_output/{run_name}'
analyzer_path = f'{kilosort_path}/analyzer'
phy_path = f'{base_path}/phy'

print(f'preproc path: {preproc_path}')

# ========================================================================
# Kilosort
# ========================================================================
print("Running Kilosort4...")

sorting_script = f""
rec = si.load(preproc_path)
print(rec.get_num_channels())
print(rec.channel_ids)
sorting = ss.run_sorter(
    'kilosort4',
    recording=rec,
    folder= kilosort_path,
    verbose=True,
    do_correction=DO_CORRECTION,
    torch_device= 'cuda',
    n_jobs=N_JOBS_SORT,
    batch_size=BATCH_SIZE,
    do_CAR=DO_CAR
)
print("Kilosort4 complete.")

# ========================================================================
# Computing statistics for phy
# ========================================================================
print("Loading results and computing metrics...")
rec_saved   = si.load(preproc_path)
sorting_KS4 = se.read_kilosort(f'{kilosort_path}/sorter_output')

sorting_analyzer = si.create_sorting_analyzer(
    sorting_KS4, rec_saved,
    folder=analyzer_path,
    overwrite=True
)
sorting_analyzer.compute(['random_spikes', 'waveforms', 'templates', 'spike_amplitudes'], n_jobs=10)
sorting_analyzer.compute(['principal_components'], n_jobs=10)
sorting_analyzer.compute(['noise_levels', 'spike_locations'], n_jobs=10)
sorting_analyzer.compute(['quality_metrics'], n_jobs=N_JOBS_METRICS)
# ========================================================================
# Drift metrics
# ========================================================================
sorting_analyzer = si.load_sorting_analyzer(analyzer_path)
print(sorting_analyzer.get_extension('spike_locations'))
quality_metrics = sorting_analyzer.get_extension('quality_metrics').get_data()
drift_ptps, drift_stds, drift_mads = sqm.compute_drift_metrics(
    sorting_analyzer=sorting_analyzer,
    interval_s=60)

print(f"Median probe drift (ptp): {np.median(list(drift_ptps.values())):.2f} um")
print(f"Mean probe drift (ptp):   {np.mean(list(drift_ptps.values())):.2f} um")
# ========================================================================
# 4. Apply QC metrics and export to phy
# ========================================================================
good_metrics    = quality_metrics.query(CURATION_RULE)
curated_ids     = list(good_metrics.index)
print(f"Units passing auto-curation ({CURATION_RULE}): {len(curated_ids)}")

curated_analyzer = sorting_analyzer.select_units(curated_ids)
export_to_phy(curated_analyzer, output_folder=phy_path)
print(f"Exported to Phy: {phy_path}")
print("Done! Open Phy with:")
print(f"  phy template-gui {phy_path}/params.py")