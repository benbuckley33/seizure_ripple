#This is the code for the main ripple presentation figure where I show vertically stacked SW-Ripples

"""
Neuropixels AP-band trace plotter
----------------------------------
Extracts a single channel over a defined time window from a SpikeGLX .bin file,
plots the raw trace and a bandpass-filtered version (100–250 Hz) stacked vertically.
Both panels have black backgrounds with transparent figure backgrounds.

Hard-coded parameters (edit as needed):
    BIN_FILE   – path to the .ap.bin recording
    CHANNEL    – 0-based channel index (302 here)
    T_START    – window start in seconds
    T_END      – window end in seconds
    BP_LOW     – bandpass lower corner (Hz)
    BP_HIGH    – bandpass upper corner (Hz)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt

# ── Hard-coded parameters ──────────────────────────────────────────────────────
BIN_FILE = Path('/media/ben3X/(A)Apollo_Implant/Processed/A001/spike_sorting/catgt_output/catgt_real_11-1_recording7_g0/real_11-1_recording7_g0_tcat.imec0.ap.bin'
)
CHANNEL  = 302        # 0-based channel index
T_START  = 29.5       # seconds
T_END    = 30.5       # seconds
BP_LOW   = 100        # Hz
BP_HIGH  = 250        # Hz
OUTPUT   = Path("neuropixels_trace.png")
# ──────────────────────────────────────────────────────────────────────────────


def read_meta(bin_path: Path) -> dict:
    """Parse the SpikeGLX .meta file sitting next to the .bin."""
    meta_path = bin_path.with_suffix(".meta")
    meta = {}
    with open(meta_path, "r") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                key, val = line.split("=", 1)
                meta[key.strip()] = val.strip()
    return meta


def load_channel(bin_path: Path, meta: dict, channel: int,
                 t_start: float, t_end: float) -> tuple[np.ndarray, float]:
    """
    Memory-map the binary and extract one channel over [t_start, t_end].
    Returns (trace_uV, sample_rate).
    """
    n_chans   = int(meta["nSavedChans"])
    samp_rate = float(meta["imSampRate"])
    # uV conversion: imAiRangeMax / (2^(bitDepth-1))
    # SpikeGLX AP: ±0.6 V range, 10× gain, 10-bit signed → gain corrected below
    # Easier: use the standard SpikeGLX formula
    # Vmax = imAiRangeMax (V), gain from imProbeOpt or channel map
    # For Neuropixels 1.0/2.0 the standard scalar is:
    uv_per_bit = float(meta.get("imAiRangeMax", 0.6)) / 512.0 * 1e6 / float(
        meta.get("imGain", 500)
    )

    s_start = int(t_start * samp_rate)
    s_end   = int(t_end   * samp_rate)

    # Memory-map as int16 array shaped (n_samples_total * n_chans,)
    mm = np.memmap(bin_path, dtype="int16", mode="r")
    total_samples = len(mm) // n_chans
    s_end = min(s_end, total_samples)

    # Reshape to (total_samples, n_chans) and slice
    data = mm[s_start * n_chans : s_end * n_chans].reshape(-1, n_chans)
    trace = data[:, channel].astype(np.float32) * uv_per_bit

    return trace, samp_rate


def bandpass(trace: np.ndarray, fs: float, low: float, high: float,
             order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter."""
    sos_b, sos_a = butter(order, [low, high], btype="band", fs=fs, output="ba")
    return filtfilt(sos_b, sos_a, trace)


def plot(raw: np.ndarray, filtered: np.ndarray, fs: float,
         t_start: float, channel: int, out_path: Path) -> None:
    n = len(raw)
    t = np.linspace(t_start, t_start + n / fs, n)

    PANEL_BG    = "black"
    LINE_COLORS = ["cyan", "#00008B"]   # raw = cyan, bandpass = dark blue
    LW = 0.6

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 5),
        sharex=True,
        facecolor="none",          # transparent figure background
    )
    fig.subplots_adjust(hspace=0.08, left=0.07, right=0.98, top=0.93, bottom=0.10)

    panel_labels = [
        f"Channel {channel}  |  Raw  ({t_start}–{t_start + n/fs:.1f} s)",
        f"Bandpass {BP_LOW}–{BP_HIGH} Hz",
    ]
    traces = [raw, filtered]

    for ax, trace, label, color in zip(axes, traces, panel_labels, LINE_COLORS):
        ax.set_facecolor(PANEL_BG)
        ax.plot(t, trace, color=color, lw=LW, rasterized=True)
        ax.set_ylabel("µV", color="white", fontsize=8)
        ax.tick_params(colors="white", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("white")
        ax.text(0.01, 0.93, label, transform=ax.transAxes,
                color="white", fontsize=8, va="top")

    axes[-1].set_xlabel("Time (s)", color="white", fontsize=8)

    fig.savefig(out_path, dpi=300, transparent=True,
                bbox_inches="tight", facecolor="none")
    print(f"Saved → {out_path.resolve()}")


def main():
    print(f"Reading meta …")
    meta = read_meta(BIN_FILE)
    print(f"  n_chans   = {meta['nSavedChans']}")
    print(f"  samp_rate = {meta['imSampRate']} Hz")

    print(f"Loading channel {CHANNEL}, {T_START}–{T_END} s …")
    raw, fs = load_channel(BIN_FILE, meta, CHANNEL, T_START, T_END)
    print(f"  samples loaded: {len(raw)}")

    print(f"Bandpass filtering {BP_LOW}–{BP_HIGH} Hz …")
    bp = bandpass(raw, fs, BP_LOW, BP_HIGH)

    print("Plotting …")
    plot(raw, bp, fs, T_START, CHANNEL, OUTPUT)


if __name__ == "__main__":
    main()