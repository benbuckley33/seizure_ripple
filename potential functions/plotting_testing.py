import numpy as np
import json
import matplotlib.pyplot as plt
from matplotlib import widgets

SAVE_PATH = '/media/ben3X/(C)LFP_Ripples/Processed/01_29_24'

noise_pct_thresh = 0.20   # match detection script
theta_pct_thresh = 0.30   # match detection script

# ============================================================
# LOAD
# ============================================================

lfp               = np.load(f'{SAVE_PATH}/lfp.npy')
ripple_filtered   = np.load(f'{SAVE_PATH}/ripple_filtered.npy')
ripple_env_rms    = np.load(f'{SAVE_PATH}/ripple_envs_rms.npy')
ripple_env_smooth = np.load(f'{SAVE_PATH}/ripple_envs_smooth.npy')
cort_env          = np.load(f'{SAVE_PATH}/cort_env.npy')
pct_above         = np.load(f'{SAVE_PATH}/cort_pct_above.npy')
noise_mask        = np.load(f'{SAVE_PATH}/noise_mask.npy')
theta_env         = np.load(f'{SAVE_PATH}/theta_env.npy')   # z-scored RMS of 6-10Hz
theta_pct         = np.load(f'{SAVE_PATH}/theta_pct.npy')   # pct-above in window
theta_mask        = np.load(f'{SAVE_PATH}/theta_mask.npy')
sw_mask           = np.load(f'{SAVE_PATH}/sw_mask.npy')

fs = int(np.load(f'{SAVE_PATH}/fs.npy')[0])

with open(f'{SAVE_PATH}/validated_ripples.json') as f:
    validated = json.load(f)

with open(f'{SAVE_PATH}/detection_settings.json') as f:
    settings = json.load(f)

# cortical channel — last channel in the array
cortical_ch = lfp.shape[1] - 1

# ============================================================
# SETTINGS
# ============================================================

hipp_ch    = 0
window_sec = 3
half       = int(window_sec / 2 * fs)
current    = [0]

# ============================================================
# FIGURE — 9 panels
# ============================================================
#
#  0  Raw LFP (hippocampus)
#  1  Ripple band (100–250 Hz)
#  2  RMS envelope (z-scored, drives detection)
#  3  Smooth envelope (z-scored, comparison)
#  4  Cortical raw signal (unfiltered)
#  5  Cortical envelope being thresholded (smoothed abs z)
#  6  Cortical pct-above (noise diagnostic)
#  7  Theta envelope (z-scored RMS of 6-10Hz)
#  8  Theta pct-above (theta diagnostic)
#
# ============================================================

fig, axes = plt.subplots(9, 1, figsize=(15, 22), sharex=True)

plt.subplots_adjust(bottom=0.08, hspace=0.40)

# ============================================================
# DRAW
# ============================================================

def draw(idx):

    r = validated[idx]

    center = (r['start_sample'] + r['end_sample']) // 2
    start  = max(0, center - half)
    stop   = min(lfp.shape[0], center + half)

    t = np.arange(start, stop) / fs

    for ax in axes:
        ax.cla()

    event_kw = dict(color='red',       alpha=0.25)
    vline_kw = dict(color='red',       alpha=0.50, lw=0.8)
    sw_kw    = dict(color='steelblue', alpha=0.12)
    noise_kw = dict(color='red',       alpha=0.15)
    theta_kw = dict(color='purple',    alpha=0.15)

    noise_sl = noise_mask[start:stop]
    theta_sl = theta_mask[start:stop]
    sw_sl    = sw_mask[start:stop]

    def mark_event(ax):
        ax.axvspan(r['start_sample'] / fs, r['end_sample'] / fs, **event_kw)
        ax.axvline(r['start_sample'] / fs, **vline_kw)
        ax.axvline(r['end_sample']   / fs, **vline_kw)
        ax.grid(alpha=0.3)

    def shade_noise(ax, ymin, ymax):
        ax.fill_between(t, ymin, ymax, where=noise_sl, **noise_kw)

    def shade_theta(ax, ymin, ymax):
        ax.fill_between(t, ymin, ymax, where=theta_sl, **theta_kw)

    def shade_sw(ax, ymin, ymax):
        ax.fill_between(t, ymin, ymax, where=sw_sl, **sw_kw)

    # ----------------------------------------------------------
    # 0  Raw LFP (hippocampus)
    # ----------------------------------------------------------

    raw_hipp = lfp[start:stop, hipp_ch]

    axes[0].plot(t, raw_hipp, color='steelblue', lw=0.6)
    shade_noise(axes[0], raw_hipp.min(), raw_hipp.max())
    shade_theta(axes[0], raw_hipp.min(), raw_hipp.max())
    mark_event(axes[0])
    axes[0].set_ylabel('Raw LFP\n(hipp)')
    axes[0].set_title(
        f'Ripple {idx+1}/{len(validated)}  |  '
        f'dur={r["duration_ms"]:.1f} ms  |  ch={r["channels"]}  |  '
        f'red=noise  purple=theta  blue=SW'
    )

    # ----------------------------------------------------------
    # 1  Ripple band
    # ----------------------------------------------------------

    rband = ripple_filtered[start:stop, hipp_ch]

    axes[1].plot(t, rband, color='k', lw=0.6)
    shade_noise(axes[1], rband.min(), rband.max())
    shade_theta(axes[1], rband.min(), rband.max())
    mark_event(axes[1])
    axes[1].set_ylabel('Ripple band\n(100–250 Hz)')

    # ----------------------------------------------------------
    # 2  RMS envelope  (drives detection)
    # ----------------------------------------------------------

    env_r  = ripple_env_rms[start:stop, hipp_ch]
    ymax_r = max(float(env_r.max()), settings['sdP'] * 1.1)

    axes[2].plot(t, env_r, color='k', lw=1, label='RMS env')
    axes[2].axhline(settings['sdet'], color='green', linestyle='--',
                    label=f'shoulder ({settings["sdet"]})')
    axes[2].axhline(settings['sdP'],  color='red',   linestyle='--',
                    label=f'peak ({settings["sdP"]})')
    shade_sw   (axes[2], 0, ymax_r)
    shade_noise(axes[2], 0, ymax_r)
    shade_theta(axes[2], 0, ymax_r)
    mark_event (axes[2])
    axes[2].legend(loc='upper right', fontsize=7)
    rms_ms = settings.get('rms_win_sec', 0.002) * 1000
    axes[2].set_ylabel(f'RMS env (z)\n[{rms_ms:.0f} ms win]')

    # ----------------------------------------------------------
    # 3  Smooth envelope  (comparison only)
    # ----------------------------------------------------------

    env_s  = ripple_env_smooth[start:stop, hipp_ch]
    ymax_s = max(float(env_s.max()), settings['sdP'] * 1.1)

    axes[3].plot(t, env_s, color='dimgray', lw=1, linestyle='--',
                 label='Smooth env (comparison)')
    axes[3].axhline(settings['sdet'], color='green', linestyle='--',
                    label=f'shoulder ({settings["sdet"]})')
    axes[3].axhline(settings['sdP'],  color='red',   linestyle='--',
                    label=f'peak ({settings["sdP"]})')
    shade_sw   (axes[3], 0, ymax_s)
    shade_noise(axes[3], 0, ymax_s)
    shade_theta(axes[3], 0, ymax_s)
    mark_event (axes[3])
    axes[3].legend(loc='upper right', fontsize=7)
    sm_ms = settings.get('smooth_win_sec', 0.025) * 1000
    axes[3].set_ylabel(f'Smooth env (z)\n[{sm_ms:.0f} ms win]')

    # ----------------------------------------------------------
    # 4  Cortical raw signal (unfiltered)
    # ----------------------------------------------------------

    raw_cort = lfp[start:stop, cortical_ch]

    axes[4].plot(t, raw_cort, color='sienna', lw=0.6)
    shade_noise(axes[4], raw_cort.min(), raw_cort.max())
    mark_event(axes[4])
    axes[4].set_ylabel('Cortical\nraw signal')

    # ----------------------------------------------------------
    # 5  Cortical envelope being thresholded
    # ----------------------------------------------------------

    cenv   = cort_env[start:stop]
    ymax_c = max(float(cenv.max()), settings['noiseT'] * 1.2)

    axes[5].plot(t, cenv, color='darkorange', lw=1,
                 label='cort env (smoothed |z|)')
    axes[5].axhline(settings['noiseT'], color='red', linestyle='--',
                    label=f'noiseT ({settings["noiseT"]})')
    axes[5].fill_between(t, 0, ymax_c, where=noise_sl,
                         color='red', alpha=0.2, label='noise mask')
    mark_event(axes[5])
    axes[5].legend(loc='upper right', fontsize=7)
    sm_c = settings.get('noise_smooth_sec', 0.010) * 1000
    axes[5].set_ylabel(f'Cort env (|z|)\n[{sm_c:.0f} ms smooth]')

    # ----------------------------------------------------------
    # 6  Cortical pct-above  (noise diagnostic)
    # ----------------------------------------------------------

    pct = pct_above[start:stop]

    axes[6].plot(t, pct, color='darkorange', lw=1,
                 label='frac above noiseT')
    axes[6].axhline(noise_pct_thresh, color='red', linestyle='--',
                    label=f'reject thresh ({noise_pct_thresh})')
    axes[6].fill_between(t, 0, pct, where=noise_sl,
                         color='red', alpha=0.2)

    peak_pct = float(pct.max())
    peak_t   = t[int(np.argmax(pct))]
    gap      = noise_pct_thresh - peak_pct
    gap_str  = f'+{-gap:.2f} ABOVE' if gap < 0 else f'{gap:.2f} below'
    axes[6].annotate(
        f'peak={peak_pct:.2f}  ({gap_str} thresh)',
        xy=(peak_t, peak_pct), xytext=(0, 8),
        textcoords='offset points',
        fontsize=8, color='darkorange', fontweight='bold'
    )

    axes[6].set_ylim(0, 1.05)
    mark_event(axes[6])
    axes[6].legend(loc='upper right', fontsize=7)
    axes[6].set_ylabel('Cort frac\nabove noiseT')

    # ----------------------------------------------------------
    # 7  Theta envelope (z-scored RMS of 6-10Hz)
    # ----------------------------------------------------------

    tenv   = theta_env[start:stop]
    ymax_t = max(float(tenv.max()), settings['theta_std_thresh'] * 1.2)

    axes[7].plot(t, tenv, color='purple', lw=1,
                 label='theta env (z-scored RMS)')
    axes[7].axhline(settings['theta_std_thresh'], color='red', linestyle='--',
                    label=f'theta thresh ({settings["theta_std_thresh"]})')
    axes[7].fill_between(t, 0, ymax_t, where=theta_sl,
                         color='purple', alpha=0.2, label='theta mask')
    mark_event(axes[7])
    axes[7].legend(loc='upper right', fontsize=7)
    axes[7].set_ylabel('Theta env (z)\n(6–10 Hz)')

    # ----------------------------------------------------------
    # 8  Theta pct-above  (theta diagnostic)
    # ----------------------------------------------------------

    tpct = theta_pct[start:stop]

    axes[8].plot(t, tpct, color='purple', lw=1,
                 label='frac above theta thresh')
    axes[8].axhline(theta_pct_thresh, color='red', linestyle='--',
                    label=f'reject thresh ({theta_pct_thresh})')
    axes[8].fill_between(t, 0, tpct, where=theta_sl,
                         color='purple', alpha=0.2)

    peak_tpct = float(tpct.max())
    peak_tt   = t[int(np.argmax(tpct))]
    tgap      = theta_pct_thresh - peak_tpct
    tgap_str  = f'+{-tgap:.2f} ABOVE' if tgap < 0 else f'{tgap:.2f} below'
    axes[8].annotate(
        f'peak={peak_tpct:.2f}  ({tgap_str} thresh)',
        xy=(peak_tt, peak_tpct), xytext=(0, 8),
        textcoords='offset points',
        fontsize=8, color='purple', fontweight='bold'
    )

    axes[8].set_ylim(0, 1.05)
    mark_event(axes[8])
    axes[8].legend(loc='upper right', fontsize=7)
    axes[8].set_ylabel('Theta frac\nabove thresh')
    axes[8].set_xlabel('Time (s)')

    fig.canvas.draw_idle()

# ============================================================
# BUTTONS
# ============================================================

ax_prev  = plt.axes([0.32, 0.02, 0.12, 0.025])
ax_next  = plt.axes([0.56, 0.02, 0.12, 0.025])

btn_prev = widgets.Button(ax_prev, '← Prev')
btn_next = widgets.Button(ax_next, 'Next →')

def next_event(event):
    current[0] = min(current[0] + 1, len(validated) - 1)
    draw(current[0])

def prev_event(event):
    current[0] = max(current[0] - 1, 0)
    draw(current[0])

btn_next.on_clicked(next_event)
btn_prev.on_clicked(prev_event)

# ============================================================
# START
# ============================================================

draw(0)
plt.show()