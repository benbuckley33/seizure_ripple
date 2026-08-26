import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
from scipy.ndimage import uniform_filter1d
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, SpanSelector
from dataclasses import dataclass, field
#=======================================================================
#Helper functions
#=======================================================================
@dataclass
class Seizure:
    start_idx: int
    end_idx: int
    trough_idx: np.ndarray = field(default_factory=lambda: np.array([]))
    trough_val: np.ndarray = field(default_factory=lambda: np.array([]))
    accepted: bool = True  
    seizure_class: int = 1  

def bandpower_envelope(data, fs, pband):
    sos = butter(4, pband, btype='bandpass', fs=fs, output='sos')
    filtered = sosfiltfilt(sos, data)
    envelope = np.abs(hilbert(filtered))
    win = max(1, int(fs * 0.25))
    power = uniform_filter1d(envelope ** 2, size=win, mode='reflect')
    return power

def reject_noisy_periods(data, fs, rms_win_sec=30, noise_thresh_percentile=99):
    win = max(1, int(fs * rms_win_sec))
    sig_rms = np.sqrt(uniform_filter1d(data ** 2, size=win, mode='reflect'))
    thresh = np.percentile(sig_rms, noise_thresh_percentile)
    clean = data.copy()
    clean[sig_rms > thresh] = 0
    return clean, sig_rms, thresh

def merge_close_seizures(starts, ends, merge_gap_sec, fs):
    starts, ends = list(starts), list(ends)
    i = 0
    gap_samples = merge_gap_sec * fs
    while i < len(starts) - 1:
        if starts[i + 1] - ends[i] < gap_samples:
            ends[i] = ends[i + 1]
            del starts[i + 1]
            del ends[i + 1]
        else:
            i += 1
    return np.array(starts), np.array(ends)
#=======================================================================
#Main detection
#=======================================================================
def find_seizures(data, fs, pband=(8, 16), pt_cut=95, ttv=3,
                   min_seizure_dur_sec=0.5, merge_gap_sec=1,
                   time_buffer_sec=1, good_trough_interval_sec=0.05,
                   min_num_troughs=5, reject_noise=True,
                   noise_thresh_percentile=99):
 
    data = np.asarray(data, dtype=np.float64).squeeze()
    if data.ndim != 1:
        raise ValueError(
            f"find_seizures expects a 1D single-channel array, got shape {data.shape}. "
            f"Check how you're indexing your memmap (e.g. data[channel_idx], not data[channel_idx:channel_idx+1])."
        )

    if reject_noise:
        clean, sig_rms, rms_thresh = reject_noisy_periods(
            data, fs, noise_thresh_percentile=noise_thresh_percentile)
    else:
        clean, sig_rms, rms_thresh = data, None, None

    power = bandpower_envelope(clean, fs, pband)
    thresh_val = np.percentile(power, pt_cut)
    above = power > thresh_val

    rise_idx = np.where(np.diff(above.astype(int)) > 0)[0] + 1
    fall_idx = np.where(np.diff(above.astype(int)) < 0)[0] + 1

    if len(rise_idx) == 0 or len(fall_idx) == 0:
        print("No candidate seizures found at this threshold.")
        return [], clean, power, thresh_val

    if fall_idx[0] < rise_idx[0]:
        fall_idx = fall_idx[1:]
    if rise_idx[-1] > fall_idx[-1]:
        rise_idx = rise_idx[:-1]

    tb_samples = int(time_buffer_sec * fs)
    starts = rise_idx - tb_samples
    ends = fall_idx + tb_samples
    valid = (starts >= 0) & (ends < len(clean))
    starts, ends = starts[valid], ends[valid]
    starts, ends = merge_close_seizures(starts, ends, merge_gap_sec, fs)
    dur_samples = ends - starts
    keep = dur_samples >= (min_seizure_dur_sec * fs)
    starts, ends = starts[keep], ends[keep]
    ttv_val = -np.std(clean) * ttv
    good_tr_samples = good_trough_interval_sec * fs

    seizures = []
    for s, e in zip(starts, ends):
        seg = clean[s:e]
        neg_peaks, props = find_peaks(-seg, height=-ttv_val)
        trough_vals = seg[neg_peaks]
        if len(neg_peaks) > 1:
            keep_mask = np.ones(len(neg_peaks), dtype=bool)
            i = 0
            while i < len(neg_peaks) - 1:
                if not keep_mask[i]:
                    i += 1
                    continue
                j = i + 1
                while j < len(neg_peaks) and keep_mask[j] is not None and \
                        (neg_peaks[j] - neg_peaks[i]) < good_tr_samples:
                    if trough_vals[j] < trough_vals[i]:  
                        keep_mask[i] = False
                        i = j
                    else:
                        keep_mask[j] = False
                    j += 1
                i += 1
            neg_peaks = neg_peaks[keep_mask]
            trough_vals = trough_vals[keep_mask]
        if len(neg_peaks) < min_num_troughs:
            continue
        seizures.append(Seizure(
            start_idx=s, end_idx=e,
            trough_idx=neg_peaks + s,
            trough_val = trough_vals  
        ))
    print(f"Found {len(seizures)} candidate seizure(s) passing all criteria.")
    return seizures, clean, power, thresh_val
#=======================================================================
# Manual curation GUI
#=======================================================================
def curate_seizures(seizures, data, fs, pad_sec=5):
    if len(seizures) == 0:
        print("No seizures to curate.")
        return []
    state = {'i': 0}
    fig, ax = plt.subplots(figsize=(11, 4))
    plt.subplots_adjust(bottom=0.25)
    ax_c1 = plt.axes([0.50, 0.05, 0.15, 0.08])
    ax_c2 = plt.axes([0.67, 0.05, 0.15, 0.08])
    ax_c3 = plt.axes([0.84, 0.05, 0.15, 0.08])
    btn_c1 = Button(ax_c1, 'Seizure (1)', color='#c8f7c5')
    btn_c2 = Button(ax_c2, 'Seizure-like (2)', color='#fdf3b0')
    btn_c3 = Button(ax_c3, 'Not seizure (3)', color='#f7c5c5')
    class_labels = {1: "SEIZURE", 2: "SEIZURE-LIKE", 3: "NOT SEIZURE"}
    def draw(i):
        ax.clear()
        sz = seizures[i]
        pad = int(pad_sec * fs)
        lo = max(0, sz.start_idx - pad)
        hi = min(len(data), sz.end_idx + pad)
        t = np.arange(lo, hi) / fs
        ax.plot(t, data[lo:hi], 'k', linewidth=1)
        ax.axvspan(sz.start_idx / fs, sz.end_idx / fs, color='g', alpha=0.25)
        if len(sz.trough_idx):
            ax.plot(sz.trough_idx / fs, sz.trough_val, 'rv', markersize=6)
        status = class_labels[sz.seizure_class]
        ax.set_title(f"Seizure {i+1}/{len(seizures)}  [{status}]   "
                      f"start={sz.start_idx/fs:.2f}s  end={sz.end_idx/fs:.2f}s\n"
                      f"Drag on trace to redefine start/end time.")
        ax.set_xlabel("Time (s)")
        fig.canvas.draw_idle()
    def on_select(xmin, xmax):
        sz = seizures[state['i']]
        sz.start_idx = int(xmin * fs)
        sz.end_idx = int(xmax * fs)
        draw(state['i'])
    span = SpanSelector(ax, on_select, 'horizontal', useblit=True,
                         props=dict(alpha=0.15, facecolor='blue'), interactive=True)
    def advance():
        state['i'] += 1
        if state['i'] >= len(seizures):
            plt.close(fig)
        else:
            draw(state['i'])
    def set_class(cls):
        def handler(event):
            seizures[state['i']].seizure_class = cls
            advance()
        return handler
    btn_c1.on_clicked(set_class(1))
    btn_c2.on_clicked(set_class(2))
    btn_c3.on_clicked(set_class(3))
    def on_key(event):
        if event.key in ('1', '2', '3'):
            seizures[state['i']].seizure_class = int(event.key)
            advance()
    fig.canvas.mpl_connect('key_press_event', on_key)
    draw(0)
    plt.show()
    return seizures
#=======================================================================
# Saving / loading curated results
#=======================================================================
def save_seizures(seizures, fs, outpath):
    starts = np.array([sz.start_idx / fs for sz in seizures])
    ends = np.array([sz.end_idx / fs for sz in seizures])
    classes = np.array([sz.seizure_class for sz in seizures])
    out = {
        'start_sec': starts,
        'end_sec': ends,
        'class': classes,
    }
    np.save(outpath, out, allow_pickle=True)
    print(f"Saved {len(seizures)} labeled seizures to {outpath}")
    return out

