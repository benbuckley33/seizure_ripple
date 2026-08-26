#Not sure if this or the other version of this code is better plotting the traces I have shown in the presentation.

"""
Neuropixels SpikeGLX Channel Viewer — CatGT edition
-----------------------------------------------------
Reads a CatGT-processed .ap.bin file (already filtered + CAR'd) and plots
selected channels as vertically offset, colored traces with a transparent
background.

Usage:
    pip install numpy matplotlib scipy
    Edit the CONFIG block, then run:
        python neuropixels_viewer.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ─── CONFIG ──────────────────────────────────────────────────────────────────

BIN_FILE = (
    '/media/ben3X/(A)Apollo_Implant/Processed/A001/spike_sorting/catgt_output/catgt_real_11-1_recording7_g0/real_11-1_recording7_g0_tcat.imec0.ap.bin'
)

# Even channels 48–78
CHANNELS_OF_INTEREST = list(range(48, 79, 2))

# Display window (seconds) — no buffer needed, CatGT data is already clean
T_DISPLAY_START = 29.0
T_DISPLAY_END   = 31.0

# Visualization
OVERLAP     = 0.8     # increased to tighten spacing so top/bottom traces aren't clipped
COLORMAP    = "turbo"
OUTPUT_FILE = "neuropixels1_traces.svg"   # Set to None to skip saving
DPI         = 150

# ─────────────────────────────────────────────────────────────────────────────


def read_meta(bin_path: Path) -> dict:
    meta_path = bin_path.with_suffix(".meta")
    if not meta_path.exists():
        meta_path = bin_path.with_suffix("").with_suffix(".meta")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Could not find meta file next to {bin_path}\n"
            f"Tried: {bin_path.with_suffix('.meta')} and "
            f"{bin_path.with_suffix('').with_suffix('.meta')}"
        )
    meta = {}
    with open(meta_path, "r") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    print(f"Meta: {meta_path.name}")
    return meta


def get_recording_info(meta: dict):
    n_channels  = int(meta.get("nSavedChans", 385))
    sample_rate = float(meta.get("imSampRate", 30000))

    uv_per_bit = 1.0
    try:
        imro        = meta.get("imroTbl", "")
        first_ch    = imro.split(")(")[1]
        ap_gain     = float(first_ch.split()[3])
        ai_range_uv = float(meta.get("imAiRangeMax", 0.6)) * 1e6
        bit_depth   = int(meta.get("nADCBits", 10))
        uv_per_bit  = ai_range_uv / (ap_gain * (2 ** (bit_depth - 1)))
    except Exception:
        print("Warning: could not parse gain from imroTbl — using raw int16 values.")

    return n_channels, sample_rate, uv_per_bit


def load_channels(bin_path: Path, n_total_ch: int, channels: list,
                  t_start: float, t_end: float, sample_rate: float) -> np.ndarray:
    s_start = int(t_start * sample_rate)
    s_end   = int(t_end   * sample_rate)

    raw = np.memmap(bin_path, dtype="int16", mode="r")
    n_samples_total = len(raw) // n_total_ch
    raw = raw[: n_samples_total * n_total_ch].reshape(n_samples_total, n_total_ch)

    s_end = min(s_end, n_samples_total)
    data  = raw[s_start:s_end, channels].T.astype(np.float32)
    print(f"Loaded {data.shape[0]} channels × {data.shape[1]} samples "
          f"({t_start:.2f}–{t_end:.2f} s)")
    return data


def plot_traces(data_uv: np.ndarray, channels: list, t_axis: np.ndarray,
                overlap: float, colormap: str, output_file, dpi: int):
    n_ch = data_uv.shape[0]

    per_ch_amp = np.percentile(np.abs(data_uv), 99, axis=1)
    global_amp = np.median(per_ch_amp)
    global_amp = global_amp if global_amp > 0 else 1.0

    spacing = global_amp * 2.5 * (1.0 - overlap)

    cmap   = plt.get_cmap(colormap)
    colors = [cmap(i / max(n_ch - 1, 1)) for i in range(n_ch)]

    fig, ax = plt.subplots(figsize=(14, max(6, n_ch * 0.45)))

    fig.patch.set_alpha(0.0)
    ax.set_facecolor((0, 0, 0, 0))

    label_color = "#cccccc"

    for i, (ch, color) in enumerate(zip(channels, colors)):
        offset = i * spacing
        trace  = data_uv[i] - data_uv[i, 0]
        trace  = trace / global_amp * spacing * 0.9
        ax.plot(t_axis, trace + offset,
                color=color, linewidth=0.6, alpha=0.9, rasterized=True)
        ax.text(
            t_axis[0] - (t_axis[-1] - t_axis[0]) * 0.013,
            offset, f"ch {ch}",
            va="center", ha="right",
            fontsize=10.5, color=color, alpha=0.85
        )

    # Symmetric buffer on both top and bottom so no trace is clipped
    ax.set_xlim(t_axis[0], t_axis[-1])
    ax.set_ylim(-spacing * 2.1, (n_ch - 1) * spacing + spacing * 1.5)
    ax.set_yticks([])
    ax.set_xlabel("Time (s)", color="black", fontsize=14)
    ax.set_title("Right Hemisphere Probe", color='black', fontsize=13, pad=10)
    ax.tick_params(colors="black", labelsize=12)
    ax.spines["bottom"].set_color("black")
    for s in ["top", "left", "right"]:
        ax.spines[s].set_visible(False)

    plt.tight_layout()

    if output_file:
        fig.savefig(output_file, format = 'svg', dpi=dpi, bbox_inches="tight", transparent=True)
        print(f"Saved → {output_file}")

    plt.show()


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    bin_path = Path(BIN_FILE)
    if not bin_path.exists():
        raise FileNotFoundError(f"Binary file not found:\n  {bin_path}")

    meta = read_meta(bin_path)
    n_total_ch, sample_rate, uv_per_bit = get_recording_info(meta)
    print(f"  {n_total_ch} ch  |  {sample_rate:.0f} Hz  |  {uv_per_bit:.5f} µV/bit")

    data = load_channels(bin_path, n_total_ch, CHANNELS_OF_INTEREST,
                         T_DISPLAY_START, T_DISPLAY_END, sample_rate)

    data_uv = data * uv_per_bit
    t_axis  = np.linspace(T_DISPLAY_START, T_DISPLAY_END, data_uv.shape[1])

    plot_traces(data_uv, CHANNELS_OF_INTEREST,
                t_axis, OVERLAP, COLORMAP, OUTPUT_FILE, DPI)


if __name__ == "__main__":
    main()