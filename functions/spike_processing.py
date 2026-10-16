import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import sys
import subprocess
import spikeinterface.extractors as se
import spikeinterface.preprocessing as spre

# ========================================================================
# CatGT settings
# ========================================================================
CATGT_DIR       = os.path.expanduser('~/CatGT/CatGT-linux')
CATGT_FLAGS     = '-prb=0 -prb_fld -ap -gblcar'
GATE            = 0
TRIGGER         = 0
STREAM_ID       = 'imec0.ap'
# ========================================================================
# Bash arguments and paths
# ========================================================================

if len(sys.argv) != 4:
    print(f'Error: 3 arguments not passed (experiment, animal, and run name)')
    sys.exit(1)

experiment = sys.argv[1]
animal = sys.argv[2]
run_name = sys.argv[3]
raw_path = f'/media/ben4X/{experiment}/Raw/{animal}'
base_path = f'/media/ben4X/{experiment}/Processed/{animal}/spike_sorting'
preproc_path = f'{base_path}/preprocessing/{run_name}'
catgt_path = f'{base_path}/catgt_output'

os.makedirs(preproc_path, exist_ok = True)
os.makedirs(catgt_path, exist_ok = True)
# ========================================================================
# Run CatGT
# ========================================================================
print("Running CatGT...")
catgt_cmd = (
    f"cd {CATGT_DIR} && ./CatGT "
    f"-dir='{raw_path}' "
    f"-run='{run_name}' "
    f"-g={GATE} -t={TRIGGER} "
    f"-prb=0 -prb_fld -ap -ob -gblcar "
    f"-dest='{catgt_path}'"
)
print(f"CatGT command: {catgt_cmd}")
result = subprocess.run(catgt_cmd, shell=True, check=False)
print(f"CatGT return code: {result.returncode}")

if result.returncode != 0:
    raise RuntimeError("CatGT failed!")
print("CatGT complete.")

# ========================================================================
# Preprocess
# ========================================================================
probe_path = f'{catgt_path}/catgt_{run_name}_g{GATE}'
print(f"Loading from: {probe_path}")
recording = se.read_spikeglx(probe_path, stream_id=STREAM_ID)
rec_filt = spre.bandpass_filter(recording, freq_min=300, freq_max=6000)

# ==================================================================================================================
# 3. Save preprocessed recording
print(f"Saving preprocessed recording to {preproc_path}...")
rec_filt.save(folder=preproc_path, n_jobs=10, chunk_duration='20s', progress_bar=True, overwrite = True)
print("Preprocessing complete.")