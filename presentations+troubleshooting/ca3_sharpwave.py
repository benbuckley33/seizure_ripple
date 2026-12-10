"""
Sharp-wave (SW) rate: non-ictal vs ictal, immobile periods only.

Logic
-----
1. For each animal, measure the SW deflection on one chosen LFP channel for every
   ripple event (relative to a local pre-event baseline).
2. The animal's CUTOFF = mean SW amplitude over its non-ictal ripples.
3. Count "ripples with SW >= cutoff" per second of IMMOBILE time (speed < 1 cm/s) in
     - ictal periods (seizures, immobile samples only)
     - non-ictal periods, drawn at random to have the SAME cumulative time as the
       ictal immobile time (repeated many times to get a distribution).

Figure A: single SW traces (grey) + average (black), per animal.
Figure B: SW rate, non-ictal vs ictal, per animal.

Units used throughout: everything is converted to SAMPLES AT 1000 Hz
(1 sample = 1 ms) before any indexing. Seizure times are in seconds, so they get
multiplied by FS.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# CONFIG - edit these
# ----------------------------------------------------------------------------
ROOT = "/media/ben4X/(E)HPC_Acute/Processed"   # (your notes elsewhere say ben3X - check)
OUT_DIR = "/home/ben/Documents/seizrip/sw_rate_figs"
ANIMALS = ["E023", "E075", "E078"]

# Channel (column of the LFP array) where the sharp wave is biggest. FILL THESE IN.
SW_CHANNEL = {"E023": 0, "E075": 0, "E078": 0}

FS = 1000                  # LFP sampling rate (Hz) -> 1 sample = 1 ms
SPEED_THRESH = 1.0         # cm/s; immobile = speed < this
MOVE_FS = 10             # movement sampling rate in Hz. None = infer by matching
                           # the movement length to the LFP duration (check printout!)
SW_POLARITY = "auto"       # "neg" (trough), "pos" (peak) or "auto" (from the average SW)

# SW measurement windows, in ms relative to ripple CENTER (midpoint of start/end)
BASELINE_MS = (-250, -150) # pre-event baseline (mean LFP in this window)
SW_MS = (-75, 75)          # look for the SW deflection extremum in this window
PLOT_MS = (-300, 300)      # window shown in Figure A

CUTOFF_FROM = "nonictal"   # "nonictal" (recommended) or "all" ripples
CUTOFF_FRACTION = 1.0      # 1.0 = the mean. Change later for a cutoff sweep.
SEIZURE_BUFFER_S = 5.0     # non-ictal periods stay this far from any seizure
CHUNK_S = 1.0              # non-ictal time is drawn in chunks of this length
N_RESAMPLES = 1000         # random non-ictal draws (matched in total time)
N_TRACES_SHOWN = 200       # grey traces drawn per animal in Figure A
SEED = 0

# ----------------------------------------------------------------------------
# LOADERS
# ----------------------------------------------------------------------------
def load_lfp(animal):
    """LFP (n_samples, n_channels) as a memory-mapped array. 1 kHz, 0-300 Hz."""
    lfp = np.load(f"{ROOT}/{animal}/{animal}_lfp.npy", mmap_mode="r")
    if lfp.ndim == 2 and lfp.shape[0] < lfp.shape[1]:
        # stored as (channels, samples) -> view it as (samples, channels), no copy
        lfp = lfp.T
    return lfp


def load_ripples(animal):
    """Ripples as (start_samp, end_samp, rip_chans) at 1 kHz -> arrays of start/end."""
    rips = np.load(f"{ROOT}/{animal}/ripples.npy", allow_pickle=True)
    if rips.dtype != object and rips.ndim == 2:          # plain numeric (n, >=2)
        return rips[:, 0].astype(int), rips[:, 1].astype(int)
    starts = np.array([int(r[0]) for r in rips])
    ends = np.array([int(r[1]) for r in rips])
    return starts, ends


def load_seizures(animal):
    """Seizures as dicts with start_sec / end_sec -> (n, 2) array in SAMPLES."""
    sz = np.load(f"{ROOT}/{animal}/seizures.npy", allow_pickle=True)
    if sz.ndim == 0:                                     # a pickled list/dict
        sz = sz.item()
    out = [(float(s["start_sec"]) * FS, float(s["end_sec"]) * FS) for s in sz]
    return np.round(np.array(out)).astype(int).reshape(-1, 2)


def load_speed(animal, n_samples):
    """Speed (cm/s) resampled onto the 1 kHz LFP time base."""
    mv = np.load(f"{ROOT}/{animal}/movement.npy", allow_pickle=True)
    if mv.dtype == object:
        raise ValueError(f"{animal}: movement.npy is an object array "
                         f"({type(mv.flat[0])}); adapt load_speed() to its layout")
    if mv.ndim == 2:                  # (n, 2) = [time, speed]?  take the speed column
        mv = mv[:, -1]
    mv = mv.astype(float)
    fs = MOVE_FS or len(mv) / (n_samples / FS)
    print(f"  {animal}: movement {len(mv)} samples, assumed {fs:.2f} Hz "
          f"({len(mv)/fs/60:.1f} min) vs LFP {n_samples/FS/60:.1f} min")
    t_lfp = np.arange(n_samples) / FS
    return np.interp(t_lfp, np.arange(len(mv)) / fs, mv)


# ----------------------------------------------------------------------------
# SW MEASUREMENT
# ----------------------------------------------------------------------------
def event_windows(sig, centers, lo_ms, hi_ms):
    """(n_events, window) matrix of sig around each center. Events too close to the
    recording edges are returned as NaN rows."""
    lo, hi = int(lo_ms * FS / 1000), int(hi_ms * FS / 1000)
    idx = centers[:, None] + np.arange(lo, hi + 1)[None, :]
    ok = (idx[:, 0] >= 0) & (idx[:, -1] < len(sig))
    out = np.full(idx.shape, np.nan, dtype=np.float32)
    out[ok] = sig[idx[ok]]
    return out


def measure_sw(sig, centers, polarity):
    """Baseline-corrected SW amplitude per event (positive = deflection in the SW
    direction) and baseline-corrected traces for plotting."""
    traces = event_windows(sig, centers, *PLOT_MS)
    t = np.arange(PLOT_MS[0], PLOT_MS[1] + 1)               # ms axis (FS = 1000)
    base_sel = (t >= BASELINE_MS[0]) & (t <= BASELINE_MS[1])
    sw_sel = (t >= SW_MS[0]) & (t <= SW_MS[1])
    traces = traces - np.nanmean(traces[:, base_sel], axis=1, keepdims=True)
    sign = {"neg": -1, "pos": 1}[polarity]
    amp = np.nanmax(sign * traces[:, sw_sel], axis=1)       # NaN if edge event
    return amp, traces, t


def infer_polarity(traces, t):
    """Sign of the largest excursion of the AVERAGE trace in the SW window."""
    avg = np.nanmean(traces, axis=0)
    sel = (t >= SW_MS[0]) & (t <= SW_MS[1])
    return "neg" if abs(avg[sel].min()) > abs(avg[sel].max()) else "pos"


# ----------------------------------------------------------------------------
# TIME MASKS AND RATES
# ----------------------------------------------------------------------------
def interval_mask(n, intervals, pad=0):
    m = np.zeros(n, bool)
    for s, e in intervals:
        m[max(s - pad, 0):min(e + pad, n)] = True
    return m


def valid_chunks(mask, chunk):
    """Start indices of non-overlapping `chunk`-sample blocks lying fully inside True runs."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    out = []
    for s, e in zip(starts, ends):
        out.extend(range(s, e - chunk + 1, chunk))
    return np.array(out, dtype=int)


def analyse_animal(animal, rng):
    print(f"\n{animal}")
    lfp = load_lfp(animal)
    n = lfp.shape[0]
    sig = np.asarray(lfp[:, SW_CHANNEL[animal]], dtype=np.float32)   # one channel only
    r_start, r_end = load_ripples(animal)
    centers = ((r_start + r_end) // 2).astype(int)
    sz = load_seizures(animal)
    speed = load_speed(animal, n)

    ictal = interval_mask(n, sz)
    near_ictal = interval_mask(n, sz, pad=int(SEIZURE_BUFFER_S * FS))
    immobile = speed < SPEED_THRESH

    # event bookkeeping (ripples beyond the recording are dropped)
    keep = (centers >= 0) & (centers < n)
    centers = centers[keep]
    ev_ictal = ictal[centers]
    ev_immobile = immobile[centers]

    # polarity + amplitudes. Polarity is decided from NON-ictal ripples.
    _, tr_all, t = measure_sw(sig, centers, "neg")
    pol = SW_POLARITY if SW_POLARITY != "auto" else infer_polarity(tr_all[~ev_ictal], t)
    amp, traces, t = measure_sw(sig, centers, pol)
    print(f"  {len(centers)} ripples ({ev_ictal.sum()} ictal), SW polarity: {pol}")

    # cutoff = mean SW amplitude of the reference ripples
    ref = ~ev_ictal if CUTOFF_FROM == "nonictal" else np.ones_like(ev_ictal)
    cutoff = CUTOFF_FRACTION * np.nanmean(amp[ref])
    print(f"  cutoff (mean SW amplitude, {CUTOFF_FROM}): {cutoff:.4g}")
    passes = amp >= cutoff                      # NaN (edge events) -> False

    # ---- ictal rate: immobile samples inside seizures -------------------------
    ictal_imm = ictal & immobile
    T_ictal = ictal_imm.sum() / FS
    n_ictal = int((passes & ev_ictal & ev_immobile).sum())
    rate_ictal = n_ictal / T_ictal if T_ictal > 0 else np.nan

    # ---- non-ictal rate: random chunks matched to T_ictal ---------------------
    chunk = int(CHUNK_S * FS)
    pool = valid_chunks(immobile & ~near_ictal, chunk)
    n_draw = int(round(T_ictal / CHUNK_S))
    if n_draw > len(pool):
        raise RuntimeError(f"{animal}: need {n_draw} s of non-ictal immobile time, "
                           f"only {len(pool)} s available")
    good_c = centers[passes]                    # centers of ripples that pass
    # for each pool chunk, how many passing ripples start inside it?
    counts_per_chunk = np.array([np.sum((good_c >= s) & (good_c < s + chunk)) for s in pool])
    draws = np.array([counts_per_chunk[rng.choice(len(pool), n_draw, replace=False)].sum()
                      for _ in range(N_RESAMPLES)])
    rate_non = draws / (n_draw * CHUNK_S)
    print(f"  ictal immobile time {T_ictal:.1f} s -> {n_ictal} SW ripples = {rate_ictal:.3f} /s")
    print(f"  non-ictal ({n_draw*CHUNK_S:.0f} s, matched): {rate_non.mean():.3f} /s "
          f"[95%: {np.percentile(rate_non,2.5):.3f}-{np.percentile(rate_non,97.5):.3f}]")

    return dict(t=t, traces=traces[~ev_ictal], cutoff=cutoff, pol=pol,
                rate_ictal=rate_ictal, rate_non=rate_non, T_ictal=T_ictal,
                amp_nonictal=amp[~ev_ictal])


# ----------------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------------
GREY, BLACK = "#B8B8B8", "#111111"
C_NON, C_ICT = "#3B6EA8", "#D9541E"        # blue vs orange: CVD-safe pair


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)


def figure_a(res, rng):
    fig, axes = plt.subplots(1, len(res), figsize=(3.4 * len(res), 3.2), sharey=False)
    for ax, (animal, r) in zip(np.atleast_1d(axes), res.items()):
        tr = r["traces"]
        tr = tr[~np.isnan(tr).any(axis=1)]
        show = rng.choice(len(tr), min(N_TRACES_SHOWN, len(tr)), replace=False)
        sgn = -1 if r["pol"] == "neg" else 1
        ax.plot(r["t"], tr[show].T, color=GREY, lw=0.5, alpha=0.5, rasterized=True)
        ax.plot(r["t"], tr.mean(axis=0), color=BLACK, lw=2)
        ax.axhline(sgn * r["cutoff"], color=BLACK, lw=0.8, ls="--")
        ax.set(title=f"{animal}  (n={len(tr)} non-ictal)", xlabel="Time from ripple centre (ms)")
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("LFP (baseline-subtracted)")
    fig.tight_layout()
    return fig


def figure_b(res):
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    for i, (animal, r) in enumerate(res.items()):
        lo, hi = np.percentile(r["rate_non"], [2.5, 97.5])
        ax.plot([0, 1], [r["rate_non"].mean(), r["rate_ictal"]], color=GREY, lw=1, zorder=1)
        ax.errorbar(0, r["rate_non"].mean(), yerr=[[r["rate_non"].mean() - lo], [hi - r["rate_non"].mean()]],
                    color=C_NON, marker="o", ms=7, capsize=3, zorder=2)
        ax.plot(1, r["rate_ictal"], "o", color=C_ICT, ms=7, zorder=2)
        ax.text(1.06, r["rate_ictal"], animal, va="center", fontsize=8)
    ax.set_xticks([0, 1], ["Non-ictal", "Ictal"])
    ax.set_xlim(-0.3, 1.4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Sharp-wave ripples ≥ cutoff (per s immobile)")
    style(ax)
    fig.tight_layout()
    return fig


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res = {a: analyse_animal(a, rng) for a in ANIMALS}
    for name, fig in (("figA_sharp_waves", figure_a(res, rng)), ("figB_sw_rates", figure_b(res))):
        fig.savefig(f"{OUT_DIR}/{name}.svg", transparent=True)   # for Inkscape
        fig.savefig(f"{OUT_DIR}/{name}.png", dpi=200)
    print(f"\nSaved figures to {OUT_DIR}")


if __name__ == "__main__":
    main()