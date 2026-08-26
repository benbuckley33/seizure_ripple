import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import widgets
from pathlib import Path
from datetime import datetime

# ============================================================
# CONFIGURATION — edit these
# ============================================================

SAVE_PATH   = '/media/ben3X/(C)LFP_Ripples/REAL_TESTING_SCOTT'
LABELS_FILE = f'{SAVE_PATH}/labels.json'

# Which channel to display
hipp_ch = 0

# Window around each candidate (seconds)
window_sec = 2.0

# ============================================================
# LOAD
# ============================================================

lfp               = np.load(f'{SAVE_PATH}/lfp.npy')
ripple_filtered   = np.load(f'{SAVE_PATH}/ripple_filtered.npy')
ripple_env_rms    = np.load(f'{SAVE_PATH}/ripple_envs_rms.npy')
cort_env          = np.load(f'{SAVE_PATH}/cort_env.npy')
noise_mask        = np.load(f'{SAVE_PATH}/noise_mask.npy')
sw_mask           = np.load(f'{SAVE_PATH}/sw_mask.npy')

fs = int(np.load(f'{SAVE_PATH}/fs.npy')[0])

with open(f'{SAVE_PATH}/validated_ripples.json') as f:
    candidates = json.load(f)

with open(f'{SAVE_PATH}/detection_settings.json') as f:
    settings = json.load(f)

half = int(window_sec / 2 * fs)

# ============================================================
# LOAD OR INITIALISE LABELS
# ============================================================
# Labels are stored as a dict keyed by candidate index (as string).
# Each entry: { "label": 1 or 0, "timestamp": "...", "start_sample": int }
# 1 = real ripple, 0 = false positive, -1 = unsure

labels_path = Path(LABELS_FILE)

if labels_path.exists():
    with open(labels_path) as f:
        labels = json.load(f)
    print(f"Loaded {len(labels)} existing labels from {LABELS_FILE}")
else:
    labels = {}
    print("Starting fresh label file.")

# ============================================================
# MODE — change this to switch what you're labelling
# ============================================================
#
#  'unsure'    — cycle through events you previously marked unsure (-1)
#  'unlabelled' — continue from first event with no label yet
#
MODE = 'unsure'

# ============================================================
# FIND STARTING EVENT BASED ON MODE
# ============================================================

def first_unsure():
    for i in range(len(candidates)):
        entry = labels.get(str(i))
        if entry is not None and entry['label'] == -1:
            return i
    print("No unsure events found — switching to unlabelled mode.")
    return first_unlabelled()

def first_unlabelled():
    for i in range(len(candidates)):
        if str(i) not in labels:
            return i
    return len(candidates) - 1

def next_target(from_idx):
    """Find next event matching current MODE, starting after from_idx."""
    for i in range(from_idx + 1, len(candidates)):
        entry = labels.get(str(i))
        if MODE == 'unsure':
            if entry is not None and entry['label'] == -1:
                return i
        else:
            if entry is None:
                return i
    # fallback — just go to next
    return min(from_idx + 1, len(candidates) - 1)

n_unsure = sum(1 for v in labels.values() if v['label'] == -1)
print(f"Unsure events: {n_unsure}")
print(f"Mode: {MODE}")

current = [first_unsure() if MODE == 'unsure' else first_unlabelled()]

# ============================================================
# FIGURE — 4 panels (streamlined for fast labelling)
# ============================================================
#
#  0  Raw LFP (hippocampus)
#  1  Ripple band
#  2  RMS envelope
#  3  Cortical env (noise reference)
#
# ============================================================

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

plt.subplots_adjust(bottom=0.18, hspace=0.35, top=0.90)

# ============================================================
# PROGRESS BAR AXIS
# ============================================================

ax_progress = fig.add_axes([0.10, 0.93, 0.80, 0.025])
ax_progress.set_xlim(0, len(candidates))
ax_progress.set_ylim(0, 1)
ax_progress.set_xticks([])
ax_progress.set_yticks([])
ax_progress.set_facecolor('#2a2a2a')

# ============================================================
# STATUS TEXT
# ============================================================

status_text = fig.text(
    0.50, 0.96, '',
    ha='center', va='center',
    fontsize=11, fontweight='bold',
    color='white',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e', edgecolor='none')
)

# ============================================================
# DRAW
# ============================================================

def get_label_color(idx):
    entry = labels.get(str(idx))
    if entry is None:
        return '#888888'
    if entry['label'] == 1:
        return '#2ecc71'
    if entry['label'] == 0:
        return '#e74c3c'
    return '#f39c12'   # unsure

def draw(idx):

    r = candidates[idx]

    center = (r['start_sample'] + r['end_sample']) // 2
    start  = max(0, center - half)
    stop   = min(lfp.shape[0], center + half)

    t = np.arange(start, stop) / fs

    for ax in axes:
        ax.cla()

    noise_sl = noise_mask[start:stop]
    sw_sl    = sw_mask[start:stop]

    # current label state
    entry     = labels.get(str(idx))
    lbl       = entry['label'] if entry else None

    # title colour reflects current label
    if lbl == 1:
        title_color = '#2ecc71'
        lbl_str = '✓ REAL'
    elif lbl == 0:
        title_color = '#e74c3c'
        lbl_str = '✗ FALSE POSITIVE'
    elif lbl == -1:
        title_color = '#f39c12'
        lbl_str = '? UNSURE'
    else:
        title_color = 'white'
        lbl_str = 'unlabelled'

    n_labelled = len(labels)
    n_real     = sum(1 for v in labels.values() if v['label'] == 1)
    n_fp       = sum(1 for v in labels.values() if v['label'] == 0)
    n_unsure   = sum(1 for v in labels.values() if v['label'] == -1)

    fig.suptitle(
        f'Candidate {idx+1}/{len(candidates)}   [{lbl_str}]   '
        f'dur={r["duration_ms"]:.1f} ms',
        color=title_color, fontsize=12, fontweight='bold', y=0.895
    )

    status_text.set_text(
        f'Labelled: {n_labelled}/{len(candidates)}   '
        f'✓ {n_real}  ✗ {n_fp}  ? {n_unsure}   '
        f'[Y] real   [N] false positive   [U] unsure   '
        f'[← →] navigate   [S] save'
    )

    def mark_event(ax):
        ax.axvspan(r['start_sample'] / fs, r['end_sample'] / fs,
                   color='white', alpha=0.15)
        ax.axvline(r['start_sample'] / fs, color='white', alpha=0.6, lw=1.0)
        ax.axvline(r['end_sample']   / fs, color='white', alpha=0.6, lw=1.0)
        ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1],
                        where=noise_sl, color='red',       alpha=0.12)
        ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1],
                        where=sw_sl,    color='steelblue', alpha=0.10)
        ax.grid(alpha=0.2, color='#555555')

    # dark background for all panels
    for ax in axes:
        ax.set_facecolor('#1a1a2e')

    # ----------------------------------------------------------
    # 0  Raw LFP
    # ----------------------------------------------------------

    raw = lfp[start:stop, hipp_ch]
    axes[0].plot(t, raw, color='#5dade2', lw=0.7)
    axes[0].axvspan(r['start_sample'] / fs, r['end_sample'] / fs,
                    color='white', alpha=0.15)
    axes[0].axvline(r['start_sample'] / fs, color='white', alpha=0.6, lw=1.0)
    axes[0].axvline(r['end_sample']   / fs, color='white', alpha=0.6, lw=1.0)
    axes[0].fill_between(t, raw.min(), raw.max(), where=noise_sl,
                         color='red', alpha=0.12)
    axes[0].fill_between(t, raw.min(), raw.max(), where=sw_sl,
                         color='steelblue', alpha=0.10)
    axes[0].grid(alpha=0.2, color='#555555')
    axes[0].set_ylabel('Raw LFP', color='white')
    axes[0].tick_params(colors='white')

    # ----------------------------------------------------------
    # 1  Ripple band
    # ----------------------------------------------------------

    rb = ripple_filtered[start:stop, hipp_ch]
    axes[1].plot(t, rb, color='#ecf0f1', lw=0.6)
    axes[1].axvspan(r['start_sample'] / fs, r['end_sample'] / fs,
                    color='white', alpha=0.15)
    axes[1].axvline(r['start_sample'] / fs, color='white', alpha=0.6, lw=1.0)
    axes[1].axvline(r['end_sample']   / fs, color='white', alpha=0.6, lw=1.0)
    axes[1].fill_between(t, rb.min(), rb.max(), where=noise_sl,
                         color='red', alpha=0.12)
    axes[1].fill_between(t, rb.min(), rb.max(), where=sw_sl,
                         color='steelblue', alpha=0.10)
    axes[1].grid(alpha=0.2, color='#555555')
    axes[1].set_ylabel('Ripple band\n(100–250 Hz)', color='white')
    axes[1].tick_params(colors='white')

    # ----------------------------------------------------------
    # 2  RMS envelope
    # ----------------------------------------------------------

    env = ripple_env_rms[start:stop, hipp_ch]
    axes[2].plot(t, env, color='#f0f0f0', lw=1.0)
    axes[2].axhline(settings['sdet'], color='#2ecc71', linestyle='--', lw=1.2,
                    label=f'shoulder ({settings["sdet"]})')
    axes[2].axhline(settings['sdP'],  color='#e74c3c', linestyle='--', lw=1.2,
                    label=f'peak ({settings["sdP"]})')
    axes[2].axvspan(r['start_sample'] / fs, r['end_sample'] / fs,
                    color='white', alpha=0.15)
    axes[2].axvline(r['start_sample'] / fs, color='white', alpha=0.6, lw=1.0)
    axes[2].axvline(r['end_sample']   / fs, color='white', alpha=0.6, lw=1.0)
    axes[2].fill_between(t, 0, env.max(), where=noise_sl,
                         color='red', alpha=0.12)
    axes[2].fill_between(t, 0, env.max(), where=sw_sl,
                         color='steelblue', alpha=0.10)
    axes[2].grid(alpha=0.2, color='#555555')
    axes[2].legend(loc='upper right', fontsize=8,
                   facecolor='#1a1a2e', labelcolor='white', framealpha=0.7)
    axes[2].set_ylabel('RMS env (z)', color='white')
    axes[2].tick_params(colors='white')

    # ----------------------------------------------------------
    # 3  Cortical envelope
    # ----------------------------------------------------------

    cenv   = cort_env[start:stop]
    ymax_c = max(float(cenv.max()), settings['noiseT'] * 1.2)

    axes[3].plot(t, cenv, color='#e67e22', lw=1.0, label='cort env')
    axes[3].axhline(settings['noiseT'], color='#e74c3c', linestyle='--', lw=1.2,
                    label=f'noiseT ({settings["noiseT"]})')
    axes[3].fill_between(t, 0, ymax_c, where=noise_sl,
                         color='red', alpha=0.25, label='noise mask')
    axes[3].axvspan(r['start_sample'] / fs, r['end_sample'] / fs,
                    color='white', alpha=0.15)
    axes[3].axvline(r['start_sample'] / fs, color='white', alpha=0.6, lw=1.0)
    axes[3].axvline(r['end_sample']   / fs, color='white', alpha=0.6, lw=1.0)
    axes[3].grid(alpha=0.2, color='#555555')
    axes[3].legend(loc='upper right', fontsize=8,
                   facecolor='#1a1a2e', labelcolor='white', framealpha=0.7)
    axes[3].set_ylabel('Cort env (|z|)', color='white')
    axes[3].set_xlabel('Time (s)', color='white')
    axes[3].tick_params(colors='white')

    for ax in axes:
        ax.spines[:].set_color('#444444')

    # ----------------------------------------------------------
    # Progress bar
    # ----------------------------------------------------------

    ax_progress.cla()
    ax_progress.set_xlim(0, len(candidates))
    ax_progress.set_ylim(0, 1)
    ax_progress.set_xticks([])
    ax_progress.set_yticks([])
    ax_progress.set_facecolor('#2a2a2a')

    for i, cand in enumerate(candidates):
        color = get_label_color(i)
        ax_progress.axvline(i, color=color, lw=0.5, alpha=0.8)

    # current position marker
    ax_progress.axvline(idx, color='white', lw=2.0)

    fig.canvas.draw_idle()

# ============================================================
# SAVE LABELS
# ============================================================

def save_labels():
    with open(labels_path, 'w') as f:
        json.dump(labels, f, indent=2)
    print(f"Saved {len(labels)} labels to {LABELS_FILE}")

# ============================================================
# LABEL ACTION
# ============================================================

def apply_label(lbl):
    """Label current event and advance to next unlabelled."""

    idx = current[0]

    labels[str(idx)] = {
        "label":        lbl,
        "start_sample": candidates[idx]['start_sample'],
        "end_sample":   candidates[idx]['end_sample'],
        "duration_ms":  candidates[idx]['duration_ms'],
        "timestamp":    datetime.now().isoformat(),
    }

    save_labels()

    current[0] = next_target(idx)
    draw(current[0])

# ============================================================
# KEYBOARD HANDLER
# ============================================================

def on_key(event):

    if event.key == 'y':          # real ripple
        apply_label(1)

    elif event.key == 'n':        # false positive
        apply_label(0)

    elif event.key == 'u':        # unsure
        apply_label(-1)

    elif event.key == 'right':    # next (no label change)
        current[0] = min(current[0] + 1, len(candidates) - 1)
        draw(current[0])

    elif event.key == 'left':     # prev (no label change)
        current[0] = max(current[0] - 1, 0)
        draw(current[0])

    elif event.key == 's':        # manual save
        save_labels()

fig.canvas.mpl_connect('key_press_event', on_key)

# ============================================================
# BUTTONS  (for mouse users)
# ============================================================

btn_kw = dict(color='#2c3e50', hovercolor='#34495e')

ax_yes    = plt.axes([0.20, 0.06, 0.12, 0.05])
ax_no     = plt.axes([0.35, 0.06, 0.12, 0.05])
ax_unsure = plt.axes([0.50, 0.06, 0.12, 0.05])
ax_prev   = plt.axes([0.68, 0.06, 0.08, 0.05])
ax_next   = plt.axes([0.77, 0.06, 0.08, 0.05])

btn_yes    = widgets.Button(ax_yes,    '✓ Real [Y]',    **btn_kw)
btn_no     = widgets.Button(ax_no,     '✗ False [N]',   **btn_kw)
btn_unsure = widgets.Button(ax_unsure, '? Unsure [U]',  **btn_kw)
btn_prev   = widgets.Button(ax_prev,   '← [←]',        **btn_kw)
btn_next   = widgets.Button(ax_next,   '→ [→]',        **btn_kw)

for btn, color in [
    (btn_yes,    '#1e8449'),
    (btn_no,     '#922b21'),
    (btn_unsure, '#9a7d0a'),
]:
    btn.label.set_color('white')
    btn.label.set_fontweight('bold')

for btn in [btn_prev, btn_next]:
    btn.label.set_color('white')

btn_yes.on_clicked   (lambda e: apply_label(1))
btn_no.on_clicked    (lambda e: apply_label(0))
btn_unsure.on_clicked(lambda e: apply_label(-1))
btn_prev.on_clicked  (lambda e: (setattr(current, '__setitem__', None) or
                                  current.__setitem__(0, max(current[0]-1, 0)))
                                  or draw(current[0]))
btn_next.on_clicked  (lambda e: (current.__setitem__(0, min(current[0]+1,
                                  len(candidates)-1))) or draw(current[0]))

# fix the prev/next buttons — simpler approach
def go_prev(event):
    current[0] = max(current[0] - 1, 0)
    draw(current[0])

def go_next(event):
    current[0] = min(current[0] + 1, len(candidates) - 1)
    draw(current[0])

btn_prev.on_clicked(go_prev)
btn_next.on_clicked(go_next)

# ============================================================
# LEGEND
# ============================================================

fig.text(0.10, 0.025,
         '  Progress bar:  ',
         color='white', fontsize=8, va='center')

for color, label in [('#888888', 'unlabelled'),
                     ('#2ecc71', 'real'),
                     ('#e74c3c', 'false positive'),
                     ('#f39c12', 'unsure')]:
    fig.text(0.0, 0.0, '', color=color)   # dummy for spacing

legend_elements = [
    mpatches.Patch(color='#888888', label='unlabelled'),
    mpatches.Patch(color='#2ecc71', label='real'),
    mpatches.Patch(color='#e74c3c', label='false positive'),
    mpatches.Patch(color='#f39c12', label='unsure'),
]

fig.legend(handles=legend_elements, loc='lower center',
           ncol=4, bbox_to_anchor=(0.5, 0.005),
           facecolor='#2a2a2a', labelcolor='white',
           fontsize=8, framealpha=0.8)

# ============================================================
# DARK FIGURE BACKGROUND
# ============================================================

fig.patch.set_facecolor('#0f0f1a')

# ============================================================
# START
# ============================================================

print(f"\nStarting at candidate {current[0]+1}/{len(candidates)}")
print(f"Already labelled: {len(labels)}")
print(f"\nKeyboard shortcuts:")
print(f"  Y = real ripple")
print(f"  N = false positive")
print(f"  U = unsure")
print(f"  ← → = navigate without labelling")
print(f"  S = save\n")

draw(current[0])
plt.show()