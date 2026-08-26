"""
Manual Ripple Annotator
========================
Scroll through LFP recordings and manually mark ripple start/end
by clicking and dragging on the raw trace.

Supports:
  - adicht .mat files  (set MODE = 'mat')
  - SpikeGLX .bin files (set MODE = 'bin')

Controls:
  Click + drag   : mark a ripple (release to confirm)
  Right-click    : delete the nearest ripple marker
  ← / →          : scroll one window left/right
  Shift + ← / →  : scroll half a window
  G              : go to a specific time (prompted)
  S              : save annotations
  Q              : quit and save

Output:
  A JSON file per recording with ripple start/end times in seconds.
"""

import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button
from scipy import signal
from pathlib import Path

# ============================================================
# CONFIGURATION — edit this section
# ============================================================

MODE = ''   # 'mat' or 'bin'

BIN_CONFIG = {
    'path':        '/media/ben3X/(A)Apollo_Implant/processed/lfp/A001/recording7a_lfp.npy',
    'meta_path':   None,
    'n_channels':  385,
    'fs':          30000,
    'dtype':       'int16',
    'hpc_ch':      72,
    'hpc_ch2':     310,
    'scale':       0.195,
    'fs_target':   1000,
    'max_sec':     600,
    'output':      '/media/ben3X/(A)Apollo_Implant/processed/lfp/A001/manual_ripples.json',
}

MAT_CONFIG = {
    'path':   '/media/ben3X/(C)LFP_Ripples/Raw/C017/20260606.mat',
    'format': 'labchart',  # 'simple' for x14-style, 'labchart' for raw export
    'hpc_key': 'x14',      # only used if format == 'simple'
    'cort_key': 'x13',     # only used if format == 'simple'
    'fs':     2000,
    'scale':  1e6,
    'output': '/media/ben3X/(C)LFP_Ripples/Raw/C017/manual_ripples.json',
}

# Display settings
WINDOW_SEC   = 7.0    # visible window width in seconds
RIPPLE_LOW   = 100    # bandpass low Hz
RIPPLE_HIGH  = 250    # bandpass high Hz

# ============================================================
# LOAD DATA
# ============================================================

def load_mat(cfg):
    import scipy.io
    print(f"Loading {cfg['path']}...")

    if cfg['format'] == 'labchart':
        mat = scipy.io.loadmat(cfg['path'], variable_names=['data', 'datastart', 'dataend'])
        datastart = mat['datastart'].flatten().astype(int) - 1  # convert to 0-indexed
        dataend   = mat['dataend'].flatten().astype(int)
        hpc  = mat['data'][0, datastart[0]:dataend[0]].astype(np.float32) * cfg['scale']
        cort = mat['data'][0, datastart[1]:dataend[1]].astype(np.float32) * cfg['scale']
    else:
        mat  = scipy.io.loadmat(cfg['path'], variable_names=[cfg['hpc_key'], cfg['cort_key']])
        hpc  = mat[cfg['hpc_key']].squeeze().astype(np.float32) * cfg['scale']
        cort = mat[cfg['cort_key']].squeeze().astype(np.float32) * cfg['scale']

    fs = cfg['fs']
    print(f"Loaded {len(hpc)/fs/3600:.2f} hours  fs={fs} Hz")
    return hpc, cort, fs, cfg['output']


def parse_spikeglx_meta(meta_path):
    """Read SpikeGLX .meta file and return dict of key params."""

    params = {}

    with open(meta_path) as f:
        for line in f:
            if '=' in line:
                k, v = line.strip().split('=', 1)
                params[k.strip()] = v.strip()

    fs         = float(params.get('imSampRate', 30000))
    n_channels = int(params.get('nSavedChans', 385))
    dtype      = 'int16'

    return fs, n_channels, dtype


def load_bin(cfg):
    import numpy as np
    path = Path(cfg['path'])
    meta_path = cfg['meta_path']

    if meta_path is None:
        candidate = path.with_suffix('.meta')
        if candidate.exists():
            meta_path = candidate

    if meta_path is not None:
        fs, n_channels, dtype = parse_spikeglx_meta(meta_path)
    else:
        fs         = cfg['fs']
        n_channels = cfg['n_channels']
        dtype      = cfg['dtype']

    fs_target  = cfg['fs_target']
    max_sec    = cfg['max_sec']
    ch         = cfg['hpc_ch']
    ch2        = cfg['hpc_ch2']
    scale      = cfg['scale']

    # since this is already a processed memmap at 1000Hz
    raw = np.memmap(path, dtype='float32', mode='r')
    file_size = raw.shape[0]
    n_ch = 384
    n_samples = file_size // n_ch
    raw = raw.reshape(n_samples, n_ch)

    max_samples = int(max_sec * fs_target)
    raw = raw[:max_samples, :]

    hpc  = raw[:, ch].astype(np.float32)
    hpc2 = raw[:, ch2].astype(np.float32)

    cort = np.zeros_like(hpc)

    print(f"Loaded {len(hpc)/fs_target:.1f}s  fs={fs_target} Hz")
    return hpc, hpc2, cort, int(fs_target), cfg['output']


if MODE == 'mat':
    hpc, cort, fs, OUTPUT_PATH = load_mat(MAT_CONFIG)
    has_cortical = True
elif MODE == 'bin':
    hpc, hpc2, cort, fs, OUTPUT_PATH = load_bin(BIN_CONFIG)
    has_cortical = False
else:
    raise ValueError(f"Unknown MODE: {MODE}")

n_samples   = len(hpc)
total_sec   = n_samples / fs

# ============================================================
# BANDPASS FILTER
# ============================================================

print("Bandpass filtering for ripple band...")

sos         = signal.butter(4,
                            [RIPPLE_LOW / (fs/2), RIPPLE_HIGH / (fs/2)],
                            btype='band', output='sos')
hpc_ripple  = signal.sosfiltfilt(sos, hpc).astype(np.float32)
hpc2_ripple = signal.sosfiltfilt(sos, hpc2).astype(np.float32) if hpc2 is not None else None

# ============================================================
# LOAD EXISTING ANNOTATIONS IF ANY
# ============================================================

output_path = Path(OUTPUT_PATH)

if output_path.exists():
    with open(output_path) as f:
        annotations = json.load(f)
    print(f"Loaded {len(annotations)} existing annotations from {OUTPUT_PATH}")
else:
    annotations = []
    print("Starting fresh annotation file.")

# ============================================================
# STATE
# ============================================================

window_samples = int(WINDOW_SEC * fs)
half_win       = window_samples // 2

view_start     = [0]          # current window start in samples
drag_start_t   = [None]       # time of drag start (seconds)
is_dragging    = [False]
drag_patch     = [None]       # temporary rectangle during drag


# ============================================================
# FIGURE
# ============================================================

if MODE == 'mat':
    hpc2 = None
    n_panels = 3 if has_cortical else 2
elif MODE == 'bin':
    n_panels = 4

fig, axes = plt.subplots(n_panels, 1, figsize=(16, 10), sharex=True)

if n_panels == 4:
    ax_raw, ax_rip, ax_raw2, ax_rip2 = axes
    ax_cort = None
elif n_panels == 3:
    ax_raw, ax_rip, ax_cort = axes
    ax_raw2 = ax_rip2 = None
else:
    ax_raw, ax_rip = axes
    ax_cort = ax_raw2 = ax_rip2 = None

# ============================================================
# PROGRESS BAR
# ============================================================

ax_prog = fig.add_axes([0.10, 0.95, 0.80, 0.020])
ax_prog.set_facecolor('#2a2a2a')
ax_prog.set_xlim(0, total_sec)
ax_prog.set_ylim(0, 1)
ax_prog.set_xticks([])
ax_prog.set_yticks([])

# ============================================================
# DRAW
# ============================================================

def draw():
    s = view_start[0]
    e = min(n_samples, s + window_samples)
    t = np.arange(s, e) / fs

    for ax in axes:
        ax.cla()
        ax.set_facecolor('#1a1a2e')
        ax.tick_params(colors='white')
        ax.spines[:].set_color('#444444')
        ax.grid(alpha=0.15, color='#555555')

    t_start_sec = s / fs
    t_end_sec   = e / fs

    # --- raw LFP ch1 ---
    ax_raw.plot(t, hpc[s:e], color='#5dade2', lw=0.7)
    ax_raw.set_ylabel('Raw LFP ch1 (µV)', color='white', fontsize=9)

    # --- ripple band ch1 ---
    ax_rip.plot(t, hpc_ripple[s:e], color='#ecf0f1', lw=0.7)
    ax_rip.set_ylabel(f'Ripple band ch1\n({RIPPLE_LOW}–{RIPPLE_HIGH} Hz)', color='white', fontsize=9)

    # --- raw LFP ch2 ---
    if ax_raw2 is not None:
        ax_raw2.plot(t, hpc2[s:e], color='#a29bfe', lw=0.7)
        ax_raw2.set_ylabel('Raw LFP ch2 (µV)', color='white', fontsize=9)

    # --- ripple band ch2 ---
    if ax_rip2 is not None:
        ax_rip2.plot(t, hpc2_ripple[s:e], color='#fd79a8', lw=0.7)
        ax_rip2.set_ylabel(f'Ripple band ch2\n({RIPPLE_LOW}–{RIPPLE_HIGH} Hz)', color='white', fontsize=9)
        ax_rip2.set_xlabel('Time (s)', color='white', fontsize=9)

    # --- cortical (mat only) ---
    if ax_cort is not None:
        ax_cort.plot(t, cort[s:e], color='#e67e22', lw=0.6)
        ax_cort.set_ylabel('Cortical (µV)', color='white', fontsize=9)
        ax_cort.set_xlabel('Time (s)', color='white', fontsize=9)
    elif ax_rip2 is None:
        ax_rip.set_xlabel('Time (s)', color='white', fontsize=9)

    # --- annotations ---
    for ann in annotations:
        a0, a1 = ann['start_sec'], ann['end_sec']
        if a1 < t_start_sec or a0 > t_end_sec:
            continue
        for ax in axes:
            ax.axvspan(a0, a1, color='#f1c40f', alpha=0.30, zorder=2)
            ax.axvline(a0, color='#f1c40f', lw=1.0, alpha=0.8, zorder=3)
            ax.axvline(a1, color='#f1c40f', lw=1.0, alpha=0.8, zorder=3)

    # --- title ---
    fig.suptitle(
        f't = {s/fs:.1f}s / {total_sec:.0f}s   |   '
        f'{len(annotations)} ripples marked   |   '
        f'drag to mark  •  right-click to delete  •  ← → scroll  •  S save  •  Q quit',
        color='white', fontsize=9
    )

    # --- progress bar ---
    ax_prog.cla()
    ax_prog.set_facecolor('#2a2a2a')
    ax_prog.set_xlim(0, total_sec)
    ax_prog.set_ylim(0, 1)
    ax_prog.set_xticks([])
    ax_prog.set_yticks([])
    for ann in annotations:
        ax_prog.axvline(ann['start_sec'], color='#f1c40f', lw=1.0, alpha=0.8)
    ax_prog.axvspan(t_start_sec, t_end_sec, color='white', alpha=0.15)

    fig.canvas.draw_idle()

# ============================================================
# ANNOTATION HELPERS
# ============================================================

def save_annotations():

    # sort by start time before saving
    annotations.sort(key=lambda x: x['start_sec'])

    with open(output_path, 'w') as f:
        json.dump(annotations, f, indent=2)

    print(f"Saved {len(annotations)} annotations → {output_path}")


def delete_nearest(t_click):
    """Delete the annotation whose midpoint is closest to t_click."""

    if not annotations:
        return

    dists = [abs((a['start_sec'] + a['end_sec']) / 2 - t_click)
             for a in annotations]
    idx   = int(np.argmin(dists))

    # only delete if within 0.5s of click
    if dists[idx] < 0.5:
        removed = annotations.pop(idx)
        print(f"Deleted ripple at {removed['start_sec']:.3f}–"
              f"{removed['end_sec']:.3f}s")
        draw()

# ============================================================
# MOUSE EVENTS
# ============================================================

def on_press(event):

    if event.inaxes not in axes:
        return

    # right-click = delete nearest
    if event.button == 3:
        delete_nearest(event.xdata)
        return

    if event.button == 1:
        drag_start_t[0] = event.xdata
        is_dragging[0]  = True

        # create temporary drag patch on raw axis
        if drag_patch[0] is not None:
            try:
                drag_patch[0].remove()
            except Exception:
                pass

        patch = mpatches.Rectangle(
            (event.xdata, ax_raw.get_ylim()[0]),
            0,
            ax_raw.get_ylim()[1] - ax_raw.get_ylim()[0],
            color='#f1c40f', alpha=0.25, zorder=5
        )
        ax_raw.add_patch(patch)
        drag_patch[0] = patch


def on_motion(event):

    if not is_dragging[0]:
        return

    if event.inaxes not in axes or event.xdata is None:
        return

    if drag_patch[0] is not None:
        t0    = drag_start_t[0]
        t1    = event.xdata
        left  = min(t0, t1)
        width = abs(t1 - t0)
        drag_patch[0].set_x(left)
        drag_patch[0].set_width(width)
        fig.canvas.draw_idle()


def on_release(event):

    if not is_dragging[0]:
        return

    is_dragging[0] = False

    if drag_patch[0] is not None:
        try:
            drag_patch[0].remove()
        except Exception:
            pass
        drag_patch[0] = None

    if event.xdata is None or drag_start_t[0] is None:
        draw()
        return

    t0 = drag_start_t[0]
    t1 = event.xdata

    # ignore accidental clicks (< 10ms drag)
    if abs(t1 - t0) < 0.010:
        draw()
        return

    start_sec = min(t0, t1)
    end_sec   = max(t0, t1)

    # clamp to recording bounds
    start_sec = max(0.0, start_sec)
    end_sec   = min(total_sec, end_sec)

    annotations.append({
        'start_sec':    round(start_sec, 4),
        'end_sec':      round(end_sec,   4),
        'duration_ms':  round((end_sec - start_sec) * 1000, 1),
    })

    print(f"Marked ripple: {start_sec:.3f}–{end_sec:.3f}s  "
          f"({(end_sec-start_sec)*1000:.0f} ms)")

    draw()


fig.canvas.mpl_connect('button_press_event',   on_press)
fig.canvas.mpl_connect('motion_notify_event',  on_motion)
fig.canvas.mpl_connect('button_release_event', on_release)

# ============================================================
# KEYBOARD EVENTS
# ============================================================

def on_key(event):

    step      = window_samples        # full window
    half_step = window_samples // 2   # half window

    if event.key == 'right':
        view_start[0] = min(view_start[0] + step,
                            n_samples - window_samples)
        draw()

    elif event.key == 'left':
        view_start[0] = max(0, view_start[0] - step)
        draw()

    elif event.key == 'shift+right':
        view_start[0] = min(view_start[0] + half_step,
                            n_samples - window_samples)
        draw()

    elif event.key == 'shift+left':
        view_start[0] = max(0, view_start[0] - half_step)
        draw()

    elif event.key == 'g':
        # go to specific time
        try:
            t_input = float(input("Go to time (seconds): "))
            sample  = int(t_input * fs)
            sample  = max(0, min(sample, n_samples - window_samples))
            view_start[0] = sample
            draw()
        except ValueError:
            print("Invalid time input.")

    elif event.key == 's':
        save_annotations()

    elif event.key == 'q':
        save_annotations()
        plt.close('all')


fig.canvas.mpl_connect('key_press_event', on_key)

# ============================================================
# BUTTONS
# ============================================================

btn_kw = dict(color='#2c3e50', hovercolor='#34495e')

ax_prev  = plt.axes([0.10, 0.03, 0.10, 0.04])
ax_next  = plt.axes([0.21, 0.03, 0.10, 0.04])
ax_save  = plt.axes([0.45, 0.03, 0.10, 0.04])
ax_stats = plt.axes([0.57, 0.03, 0.14, 0.04])

btn_prev  = Button(ax_prev,  '← [←]',    **btn_kw)
btn_next  = Button(ax_next,  '→ [→]',    **btn_kw)
btn_save  = Button(ax_save,  'Save [S]', **btn_kw)
btn_stats = Button(ax_stats, 'Print stats', **btn_kw)

for btn in [btn_prev, btn_next, btn_save, btn_stats]:
    btn.label.set_color('white')

def go_prev(e):
    view_start[0] = max(0, view_start[0] - window_samples)
    draw()

def go_next(e):
    view_start[0] = min(view_start[0] + window_samples,
                        n_samples - window_samples)
    draw()

def do_save(e):
    save_annotations()

def print_stats(e):
    n   = len(annotations)
    dur = [a['duration_ms'] for a in annotations]
    print(f"\n--- Annotation stats ---")
    print(f"Total ripples: {n}")
    if n > 0:
        print(f"Mean duration: {np.mean(dur):.1f} ms")
        print(f"Median duration: {np.median(dur):.1f} ms")
        print(f"Min/max: {np.min(dur):.1f} / {np.max(dur):.1f} ms")
        print(f"Rate: {n / (total_sec/60):.1f} ripples/min over "
              f"{total_sec/60:.1f} min recording")

btn_prev.on_clicked(go_prev)
btn_next.on_clicked(go_next)
btn_save.on_clicked(do_save)
btn_stats.on_clicked(print_stats)

# ============================================================
# START
# ============================================================

print(f"\nRecording: {total_sec/60:.1f} min  ({total_sec:.0f}s)")
print(f"Window: {WINDOW_SEC}s")
print(f"Output: {OUTPUT_PATH}")
print(f"\nControls:")
print(f"  Click + drag  : mark ripple")
print(f"  Right-click   : delete nearest ripple")
print(f"  ← / →         : scroll one window")
print(f"  Shift + ← / → : scroll half window")
print(f"  G             : go to specific time")
print(f"  S             : save")
print(f"  Q             : quit and save\n")

draw()
plt.show()