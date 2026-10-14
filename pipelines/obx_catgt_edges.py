import os
import sys
import subprocess

# ========================================================================
# CatGT settings
# ========================================================================
CATGT_DIR = os.path.expanduser('~/CatGT/CatGT-linux')
GATE = 0
TRIGGER = 0

# ========================================================================
# Bash arguments and paths
# ========================================================================
if len(sys.argv) != 4:
    print('Error: 3 arguments not passed (experiment, animal, and run name)')
    sys.exit(1)

experiment = sys.argv[1]
animal = sys.argv[2]
run_name = sys.argv[3]

raw_path = f'/media/ben4X/{experiment}/Raw/{animal}'
base_path = f'/media/ben4X/{experiment}/Processed/{animal}/spike_sorting'
catgt_path = f'{base_path}/catgt_output'

os.makedirs(catgt_path, exist_ok=True)

# ========================================================================
# Run CatGT on OneBox
# ========================================================================
print("Running CatGT on OneBox...")

catgt_cmd = (
    f"cd '{CATGT_DIR}' && ./CatGT "
    f"-dir='{raw_path}' "
    f"-run='{run_name}' "
    f"-g={GATE} -t={TRIGGER} "
    f"-ob -obx=0 "
    f"-dest='{catgt_path}'"
)

print(f"CatGT command: {catgt_cmd}")
result = subprocess.run(catgt_cmd, shell=True, check=False)

print(f"CatGT return code: {result.returncode}")

if result.returncode != 0:
    raise RuntimeError("CatGT failed!")
print("CatGT OneBox processing complete.")

