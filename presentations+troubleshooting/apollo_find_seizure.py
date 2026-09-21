import os
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.ndimage import uniform_filter1d
from scipy.ndimage import label


# ============================================================
# SETTINGS
# ============================================================

fs = 30000
target_fs = 500

data = '/media/ben_npx/real_11-1_recording5_g0/real_11-1_recording5_g0_imec1/real_11-1_recording5_g0_t0.imec1.ap.bin'


#'/media/ben3X/(E)HPC_Acute/Raw/E023/E023_real_g0/E023_real_g0_imec0/E023_real_g0_t0.imec0.ap.bin'


n_channels = 385
sync_channel = 384

analysis_time = 10 * 60
chunk_time = 60
overlap_time = 5

smooth_time = 2
n_top_channels = 5

min_duration = 1.0       # MUST last at least 1 second
plot_window = 10         # +/- 10 sec around candidate


# ============================================================
# FILTER
# ============================================================

sos = butter(
    4,
    [3, 7],
    btype='bandpass',
    output='sos',
    fs=target_fs
)


# ============================================================
# LOAD FILE
# ============================================================

file_size = os.path.getsize(data)

bytes_per_sample = n_channels * 2
n_samples = file_size // bytes_per_sample

max_samples = min(
    n_samples,
    int(analysis_time * fs)
)

lfp = np.memmap(
    data,
    dtype='int16',
    mode='r',
    shape=(n_samples, n_channels)
)

print(f"Analyzing {max_samples / fs / 60:.1f} min")
print(f"Channels used: {sync_channel}")


# ============================================================
# PROCESS CHUNKS
# ============================================================

all_scores = []
all_times = []

n_chunks = int(np.ceil(max_samples / (chunk_time * fs)))

for i in range(n_chunks):

    start = int(i * chunk_time * fs)
    end = min(
        int((i + 1) * chunk_time * fs),
        max_samples
    )

    read_start = max(
        0,
        start - int(overlap_time * fs)
    )

    read_end = min(
        max_samples,
        end + int(overlap_time * fs)
    )

    print(
        f"Chunk {i+1}/{n_chunks}: "
        f"{start/fs:.1f}–{end/fs:.1f} sec"
    )

    # Exclude sync channel
    chunk = np.asarray(
        lfp[read_start:read_end, :sync_channel],
        dtype=np.float32
    )

    # 30 kHz -> 500 Hz
    chunk = resample_poly(
        chunk,
        up=1,
        down=60,
        axis=0
    )

    # 3–7 Hz
    filtered = sosfiltfilt(
        sos,
        chunk,
        axis=0
    )

    # Power
    power = filtered ** 2

    # 2-sec smoothing
    smooth_samples = int(
        smooth_time * target_fs
    )

    power = uniform_filter1d(
        power,
        size=smooth_samples,
        axis=0
    )

    # Robust z-score
    median = np.median(
        power,
        axis=0
    )

    mad = np.median(
        np.abs(power - median),
        axis=0
    ) * 1.4826

    mad[mad == 0] = 1

    z = (power - median) / mad

    # Mean of strongest 10 channels
    top_channels = np.partition(
        z,
        -10,
        axis=1
    )[:, -10:]

    score = top_channels.mean(axis=1)

    # Remove overlap regions
    overlap_ds = int(
        overlap_time * target_fs
    )

    if i == 0:
        valid_start = 0
    else:
        valid_start = overlap_ds

    if end >= max_samples:
        valid_end = len(score)
    else:
        valid_end = len(score) - overlap_ds

    score = score[valid_start:valid_end]

    time = (
        np.arange(
            valid_start,
            valid_start + len(score)
        ) / target_fs
        + read_start / fs
    )

    all_scores.append(score)
    all_times.append(time)


# ============================================================
# COMBINE
# ============================================================

score = np.concatenate(all_scores)
time = np.concatenate(all_times)

print("\nContinuous score created.")


# ============================================================
# DEFINE "HIGH POWER"
#
# Use a robust threshold based on the distribution of scores.
# Here: top ~1% of the continuous score distribution.
# ============================================================

threshold = np.percentile(
    score,
    90
)

print(f"\nPower threshold: {threshold:.2f}")


# ============================================================
# FIND SUSTAINED PERIODS
# ============================================================

above = score > threshold

# Find contiguous regions above threshold
labeled, n_events = label(above)

events = []

for event_num in range(1, n_events + 1):

    inds = np.where(
        labeled == event_num
    )[0]

    if len(inds) == 0:
        continue

    duration = len(inds) / target_fs

    # REQUIRE >= 1 SECOND
    if duration >= min_duration:

        peak_idx = inds[
            np.argmax(score[inds])
        ]

        events.append({
            'start': time[inds[0]],
            'end': time[inds[-1]],
            'duration': duration,
            'peak_time': time[peak_idx],
            'peak_score': score[peak_idx]
        })


# Sort strongest first
events = sorted(
    events,
    key=lambda x: x['peak_score'],
    reverse=True
)

print("\n" + "=" * 70)
print("SUSTAINED 3–7 Hz CANDIDATES")
print("=" * 70)

for i, event in enumerate(events[:10]):

    print(
        f"{i+1}: "
        f"{event['start']:.2f}–{event['end']:.2f} sec "
        f"({event['duration']:.2f} sec) | "
        f"peak = {event['peak_time']:.2f} sec | "
        f"score = {event['peak_score']:.2f}"
    )


# ============================================================
# PLOT ACTUAL 3–7 Hz WAVEFORM
# FOR TOP CANDIDATES
# ============================================================

for candidate_num, event in enumerate(events[:15]):

    center = event['peak_time']

    plot_start = max(
        0,
        center - plot_window
    )

    plot_end = min(
        max_samples / fs,
        center + plot_window
    )

    # --------------------------------------------------------
    # Read the raw data surrounding candidate
    # --------------------------------------------------------

    raw_start = int(
        plot_start * fs
    )

    raw_end = int(
        plot_end * fs
    )

    raw = np.asarray(
        lfp[raw_start:raw_end, :sync_channel],
        dtype=np.float32
    )

    # Downsample
    raw_ds = resample_poly(
        raw,
        up=1,
        down=60,
        axis=0
    )

    # Filter 3–7 Hz
    filtered = sosfiltfilt(
        sos,
        raw_ds,
        axis=0
    )

    plot_time = (
        np.arange(len(filtered))
        / target_fs
        + plot_start
        - center
    )

    # --------------------------------------------------------
    # Find strongest channels at candidate
    # --------------------------------------------------------

    center_idx = int(
        (center - plot_start)
        * target_fs
    )

    # Calculate power around candidate
    local_power = np.mean(
        filtered[
            max(0, center_idx - target_fs):
            min(
                len(filtered),
                center_idx + target_fs
            )
        ] ** 2,
        axis=0
    )

    strongest_channels = np.argsort(
        local_power
    )[-n_top_channels:][::-1]

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        n_top_channels,
        1,
        figsize=(12, 10),
        sharex=True
    )

    if n_top_channels == 1:
        axes = [axes]

    for ax, ch in zip(
        axes,
        strongest_channels
    ):

        signal = filtered[:, ch]

        # Normalize only for visualization
        signal = signal / np.std(signal)

        ax.plot(
            plot_time,
            signal,
            linewidth=0.7
        )

        ax.axvline(
            0,
            linestyle='--'
        )

        ax.set_ylabel(
            f"Ch {ch}"
        )

    axes[-1].set_xlabel(
        "Time relative to candidate peak (s)"
    )

    fig.suptitle(
        f"Candidate {candidate_num + 1}: "
        f"{center:.2f} sec "
        f"| duration = {event['duration']:.2f} sec",
        fontsize=14
    )

    plt.tight_layout()
    plt.show()