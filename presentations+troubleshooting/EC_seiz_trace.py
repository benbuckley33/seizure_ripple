import numpy as np
import os
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# free up arrow keys etc. so matplotlib's toolbar shortcuts don't swallow them
for k in ('keymap.back', 'keymap.forward', 'keymap.pan', 'keymap.quit'):
    plt.rcParams[k] = []

# ============================================================================
# EDIT THESE
# ============================================================================
animal = 'E090'
npx_bin =  '/media/ben4X/(E)HPC_Acute/Raw/E090/E090_g1/E090_g1_imec0/E090_g1_t0.imec0.ap.bin'   # <-- raw wideband Neuropixels file
seizure_times = f'/media/ben4X/(E)HPC_Acute/Processed/{animal}/seizures_2.npy'
npx_ch = 52                 # Neuropixels channel to show (bottom trace)
fs_npx = 30000               # raw sample rate (Hz)
n_total_npx = 385            # 384 channels + 1 sync channel (NP2.0)
npx_dtype = 'int16'          # raw SpikeGLX data

obx_bin =  '/media/ben4X/(E)HPC_Acute/Raw/E090/E090_g1/E090_g1_t0.obx0.obx.bin'    # <-- OneBox file (cortical EEG, top trace)
obx_ch = 4                 # which OneBox analog channel is the cortical EEG
obx_gain = 2000               # amplifier gain upstream of the OneBox (1 if none)
obx_offset_sec = 0.0         # OBX time minus NPX time (s). Positive = OBX started earlier.

seizure_classes = [1]        # None = all seizures
pad_sec = 2                  # context before/after each seizure
filt_obx = True              # lowpass 100 Hz + 60 Hz notch on both traces (same as before)

# ============================================================================
# LOAD RAW NEUROPIXELS (memmapped; only the window being viewed is read)
# ============================================================================
itemsize = np.dtype(npx_dtype).itemsize
n_samples = os.path.getsize(npx_bin) // (n_total_npx * itemsize)
npx_mm = np.memmap(npx_bin, dtype=npx_dtype, mode='r', shape=(n_samples, n_total_npx))
npx_scale = (0.62 / 8192 / 80) * 1e6   # counts -> uV (NP2.0)
print(f"NPX: {n_samples/fs_npx:.0f} s at {fs_npx} Hz")

# ============================================================================
# LOAD ONEBOX (.obx.bin + .meta, SpikeGLX format, int16, interleaved channels)
# ============================================================================
def read_meta(bin_path):
    meta = {}
    with open(bin_path.replace('.bin', '.meta')) as f:
        for line in f:
            if '=' in line:
                k, v = line.strip().split('=', 1)
                meta[k.lstrip('~')] = v
    return meta

meta = read_meta(obx_bin)
n_chan_obx = int(meta['nSavedChans'])
fs_obx = float(meta.get('obSampRate', meta.get('niSampRate')))
vmax = float(meta.get('obAiRangeMax', 5.0))
imax = float(meta.get('obMaxInt', 32768))
obx_mm = np.memmap(obx_bin, dtype='int16', mode='r').reshape(-1, n_chan_obx)
obx_scale = vmax / imax / obx_gain * 1e6      # counts -> uV at the electrode
print(f"OBX: {n_chan_obx} chans, {fs_obx:.0f} Hz, {obx_mm.shape[0]/fs_obx:.0f} s")

def obx_window(t0, t1):
    """OBX trace for NPX-time window [t0, t1] s -> (time rel. to t0, uV)."""
    a, b = int(round((t0 + obx_offset_sec) * fs_obx)), int(round((t1 + obx_offset_sec) * fs_obx))
    a, b = max(a, 0), min(b, obx_mm.shape[0])
    return np.arange(b - a) / fs_obx + (a / fs_obx - obx_offset_sec), \
           obx_mm[a:b, obx_ch].astype(np.float64) * obx_scale

# ============================================================================
# SEIZURES + FILTERS
# ============================================================================
sd = np.load(seizure_times, allow_pickle=True).item()
mask = np.ones(len(sd['start_sec']), bool) if seizure_classes is None \
       else np.isin(sd['class'], seizure_classes)
seizures = list(zip(np.asarray(sd['start_sec'])[mask], np.asarray(sd['end_sec'])[mask]))
print(f"{len(seizures)} seizures")

def clean(seg, fs):
    seg = sosfiltfilt(butter(4, 100, btype='low', output='sos', fs=fs), seg)
    b, a = iirnotch(60, 30, fs)
    return filtfilt(b, a, seg)

# ============================================================================
# INTERACTIVE BROWSER  (right/left arrow or n/p to step, q to quit)
# ============================================================================
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
state = {'i': 0}

def draw():
    i = state['i']
    s, e = seizures[i]
    w0, w1 = max(0, s - pad_sec), e + pad_sec

    t_o, y_o = obx_window(w0, w1)
    if filt_obx and len(y_o) > 30:
        y_o = clean(y_o, fs_obx)
    t_o = t_o - s   # obx_window already returns absolute NPX-time, so only subtract onset

    a, b = int(round(w0 * fs_npx)), min(int(round(w1 * fs_npx)), n_samples)
    y_n = npx_mm[a:b, npx_ch].astype(np.float64) * npx_scale
    y_n = y_n - y_n.mean()
    if filt_obx:
        y_n = clean(y_n, fs_npx)
    t_n = np.arange(len(y_n)) / fs_npx + w0 - s

    for ax in (ax_top, ax_bot):
        ax.clear()
        ax.axvspan(0, e - s, color='red', alpha=0.08)
    ax_top.plot(t_o, y_o, color='tab:blue', lw=0.6)
    ax_top.set_ylabel('Cortical EEG, OneBox (\u00b5V)')
    ax_top.set_title(f'Seizure {i + 1}/{len(seizures)}  ({s:.1f}\u2013{e:.1f} s, {e - s:.1f} s long)   '
                     f'[\u2190/\u2192 to navigate]', fontsize=10, loc='left')
    ax_bot.plot(t_n, y_n, color='k', lw=0.6)
    ax_bot.set_ylabel(f'Neuropixels ch {npx_ch} (\u00b5V)')
    ax_bot.set_xlabel('Time rel. seizure onset (s)')
    ax_bot.set_xlim(-pad_sec, (e - s) + pad_sec)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.canvas.draw_idle()

def step(delta):
    state['i'] = int(np.clip(state['i'] + delta, 0, len(seizures) - 1))
    draw()

def on_key(ev):
    if ev.key in ('right', 'n'):
        step(+1)
    elif ev.key in ('left', 'p'):
        step(-1)
    elif ev.key == 'q':
        plt.close(fig)

fig.canvas.mpl_connect('key_press_event', on_key)

# on-screen buttons (work even if key presses don't reach the window)
ax_prev = fig.add_axes([0.35, 0.01, 0.12, 0.05])
ax_next = fig.add_axes([0.53, 0.01, 0.12, 0.05])
btn_prev = Button(ax_prev, '\u2190 Prev')
btn_next = Button(ax_next, 'Next \u2192')
btn_prev.on_clicked(lambda ev: step(-1))
btn_next.on_clicked(lambda ev: step(+1))
draw()
plt.show()