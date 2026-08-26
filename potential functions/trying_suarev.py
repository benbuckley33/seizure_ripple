#!/home/ben/miniconda3/bin/python


"""
detect_seizures.py

Runs pretrained AugUNet1D seizure detector on a SpikeGLX OneBox .bin file.
Outputs seizure start/stop times in seconds.

Usage:
    python detect_seizures.py <path_to_bin_file> <path_to_checkpoint>

Example:
    python detect_seizures.py /media/ben3X/\(E\)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_t0.obx0.obx.bin \
                              /home/ben/Documents/augunet1D/checkpoints/scale_0_1_epoch=26-val_loss=0.25-step=138807.00.ckpt
"""
import sys
import numpy as np
import torch
import torchaudio
from scipy.signal import sosfiltfilt, butter


# --- these come from the augunet1D repo ---
sys.path.insert(0, '/home/ben/Documents/augunet1D/augunet1D/training')
from unet.unet import UNet1D

# ──────────────────────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────────────────────
N_CHANNELS   = 13       # total channels in the .bin file
EEG_CHANNEL  = 2       # 0-indexed channel with your EEG signal
ORIG_FS      = 30303   # original sampling rate from .meta file
TARGET_FS    = 100     # what the model expects
CHUNK_SIZE   = 2000    # samples per chunk at 100 Hz (= 20 seconds)
THRESHOLD    = 0.5     # probability threshold for seizure classification
MIN_DUR_SEC  = 1.0     # ignore predicted seizures shorter than this (seconds)

# ──────────────────────────────────────────────────────────────
# Step 1: Load the raw binary file and extract EEG channel
# ──────────────────────────────────────────────────────────────
def load_eeg(bin_path, n_channels=N_CHANNELS, eeg_channel=EEG_CHANNEL):
    print(f"Loading {bin_path} ...")
    data = np.memmap(bin_path, dtype=np.int16, mode='r')
    data = data.reshape(-1, n_channels)
    eeg = data[:, eeg_channel].astype(np.float32)
    print(f"  Loaded {len(eeg)} samples ({len(eeg)/ORIG_FS/60:.1f} min) at {ORIG_FS} Hz")
    return eeg

# ──────────────────────────────────────────────────────────────
#Filter 1-100Hz 
# ──────────────────────────────────────────────────────────────
def bandpass(eeg, lfreq, hfreq):
    sos = butter(4, [lfreq,hfreq], btype = 'bandpass', output = 'sos', fs = ORIG_FS)
    return sosfiltfilt(sos = sos, x = eeg, axis = 0)

# ──────────────────────────────────────────────────────────────
# Step 2: Preprocess — resample to 100 Hz and min-max normalize
# ──────────────────────────────────────────────────────────────
def preprocess(eeg, orig_fs=ORIG_FS, target_fs=TARGET_FS):
    print(f"  Resampling from {orig_fs} Hz to {target_fs} Hz ...")
    resampler = torchaudio.transforms.Resample(orig_freq=orig_fs, new_freq=target_fs)
    eeg_tensor = torch.FloatTensor(eeg).unsqueeze(0)  # shape: (1, n_samples)
    eeg_down = resampler(eeg_tensor)[0]               # shape: (n_samples_downsampled,)

    # min-max normalize to [0, 1] — same as the inference notebook
    eeg_min = eeg_down.min()
    eeg_max = eeg_down.max()
    eeg_norm = (eeg_down - eeg_min) / (eeg_max - eeg_min)

    print(f"  After resampling: {len(eeg_norm)} samples ({len(eeg_norm)/target_fs/60:.1f} min)")
    return eeg_norm

# ──────────────────────────────────────────────────────────────
# Step 3: Split into 2000-sample chunks
# ──────────────────────────────────────────────────────────────
def make_chunks(eeg_norm, chunk_size=CHUNK_SIZE):
    n = len(eeg_norm)
    # pad the end so the last chunk is full
    remainder = n % chunk_size
    if remainder != 0:
        pad_size = chunk_size - remainder
        eeg_norm = torch.cat([eeg_norm, torch.zeros(pad_size)])
    chunks = eeg_norm.reshape(-1, chunk_size)  # shape: (n_chunks, 2000)
    return chunks, n  # return original length so we can trim later

# ──────────────────────────────────────────────────────────────
# Step 4: Load the pretrained model
# ──────────────────────────────────────────────────────────────
def load_model(ckpt_path, device):
    print(f"Loading model from {ckpt_path} ...")

    # build the model architecture (must match what was trained)
    model = UNet1D(
        normalization='batch',
        preactivation=False,
        residual=True,
        out_classes=1,
        num_encoding_blocks=5,
        encoder_kernel_sizes=[5, 5, 5, 5, 5],
        decoder_kernel_sizes=[3, 3, 3, 3],
    )

    # load weights from checkpoint
    # the checkpoint was saved by PyTorch Lightning, so we strip the 'model.' prefix
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items()}
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()
    print("  Model loaded.")
    return model

# ──────────────────────────────────────────────────────────────
# Step 5: Run inference chunk by chunk
# ──────────────────────────────────────────────────────────────
def run_inference(model, chunks, device, threshold=THRESHOLD):
    print(f"  Running inference on {len(chunks)} chunks ...")
    all_probs = []

    with torch.no_grad():
        for chunk in chunks:
            # model expects shape (batch=1, channels=1, time=2000)
            x = chunk.unsqueeze(0).unsqueeze(0).to(device)
            output = model(x)
            probs = torch.sigmoid(output).squeeze().cpu().numpy()
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs)  # shape: (total_downsampled_samples,)
    return all_probs

# ──────────────────────────────────────────────────────────────
# Step 6: Convert per-sample predictions to seizure time windows
# ──────────────────────────────────────────────────────────────
def probs_to_seizure_times(probs, n_original_samples, target_fs=TARGET_FS,
                            threshold=THRESHOLD, min_dur_sec=MIN_DUR_SEC):
    # trim padding
    probs = probs[:n_original_samples]
    preds = (probs > threshold).astype(int)

    # find transitions: 0->1 = seizure start, 1->0 = seizure end
    diff = np.diff(preds, prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends   = np.where(diff == -1)[0]

    # convert sample indices to seconds
    seizure_times = []
    for start, end in zip(starts, ends):
        duration = (end - start) / target_fs
        if duration >= min_dur_sec:
            seizure_times.append((start / target_fs, end / target_fs))

    return seizure_times, preds, probs

# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    bin_path  = sys.argv[1]
    ckpt_path = sys.argv[2]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # run the pipeline
    eeg            = load_eeg(bin_path)
    eeg_filt       = bandpass(eeg, lfreq=1, hfreq =50).copy()
    eeg_norm       = preprocess(eeg_filt)
    chunks, n_orig = make_chunks(eeg_norm)
    model          = load_model(ckpt_path, device)
    probs          = run_inference(model, chunks, device)
    seizure_times, preds, probs = probs_to_seizure_times(probs, n_orig)

    # print results
    print(f"\nFound {len(seizure_times)} seizure(s):\n")
    for i, (start, end) in enumerate(seizure_times):
        print(f"  Seizure {i+1}: {start:.1f}s – {end:.1f}s  (duration: {end-start:.1f}s)")

    # save results to a simple text file next to the bin file
    out_path = '/media/ben3X/(E)HPC_Acute/Processed/E023/seizure_times.npy'
    np.save(out_path, np.array(seizure_times))
    print(f"\nResults saved to {out_path}")