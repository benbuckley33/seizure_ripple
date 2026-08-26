import sys
sys.path.append('/home/ben/Documents/sleizure')
import numpy as np
import os
from scipy.signal import resample, butter, sosfiltfilt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import zscore
import matplotlib.pyplot as plt

def ripple_seizure_plot(npx_lfp, ripple_times, raw_cort, seizure_times, hip_ch, save_path):
#====================================================================================
#Load hippocampal traces and ripple times
#====================================================================================
    def bandpass(lfp, lfreq, hfreq, filt_order):
            sos = butter(filt_order, [lfreq, hfreq], btype = 'bandpass', output = 'sos', fs = fs)
            return sosfiltfilt(sos, lfp, axis = 0)

    def envelope_amplitude(filt_lfp, bin_time):
        abs_trace = np.abs(filt_lfp)
        win_samples = int(round(fs * bin_time))
        kernel = np.ones(win_samples) / win_samples
        if filt_lfp.ndim == 1:
            smoothed_signal = np.convolve(abs_trace, kernel, mode = 'same')
        else:
            smoothed_signal = []
            for ch in range(filt_lfp.shape[1]):
                smoothed_signal.append(np.convolve(abs_trace[:,ch], kernel, mode = 'same'))
            smoothed_signal = np.array(smoothed_signal).T
        return zscore(smoothed_signal)

    file_size = os.path.getsize(npx_lfp)
    n_samples = file_size // (384 * 4) 
    fs = 1000
    lfp = np.memmap(npx_lfp, dtype = 'float32', mode = 'r', shape = (n_samples, 384))
    hpc_lfp = lfp[:, hip_ch]
    rip_band = bandpass(hpc_lfp, 100, 250, 4)
    rip_env = envelope_amplitude(rip_band, .025)
    ripples = np.load(ripple_times, allow_pickle = True)
#====================================================================================
#Load cortical EEG and seizure times
#====================================================================================
    n_channels = 13     
    eeg_channel = 2      
    orig_fs = 30303   

    def load_eeg(bin_path, n_channels, eeg_channel):
        print(f"Loading {bin_path} ...")
        data = np.memmap(bin_path, dtype=np.int16, mode='r')
        data = data.reshape(-1, n_channels)
        eeg = data[:, eeg_channel].astype(np.float32)
        target_samples = int(round(len(eeg) / (orig_fs / 1000)))
        ds_eeg = resample(eeg, target_samples)
        print(f"  Loaded {len(eeg)} samples ({len(eeg)/orig_fs/60:.1f} min) at {orig_fs} Hz")
        return ds_eeg


    counts_to_volts = 5 / 32768
    amp_gain = 2000
    eeg = load_eeg(raw_cort, n_channels, eeg_channel)
    eeg = eeg * counts_to_volts / amp_gain * 1e6
    seizure_data = np.load(seizure_times, allow_pickle = True).item()
    class_mask = np.isin(seizure_data['class'], [1])
    seizures = list(zip(seizure_data['start_sec'][class_mask], seizure_data['end_sec'][class_mask]))
#====================================================================================
#PLOT
#====================================================================================
    offset_rip = 0
    offset_amt_rip = 10

    with PdfPages(save_path) as pdf:
        for i, (start, end) in enumerate(seizures):
            start_samp = int(start * fs)
            end_samp = int(end * fs)
            plt_start = max(0, int((start - .05) * 1000))
            plt_end = min(len(eeg), int((end + .05) * 1000))
            long_cort_start = max(0, int((start - 5) * 1000))
            long_cort_end = min(len(eeg), int((end + 5) * 1000))
            time_axis = np.arange(plt_start, plt_end) / 1000
            time_axis_cort = np.arange(long_cort_start, long_cort_end) / 1000
            max_amp = []
            for ch in range(rip_band.shape[1]):
                max_amp.append(np.mean(np.abs(rip_band[start_samp:end_samp, ch])))
            best_rip_chan = np.argmax(max_amp)
        
            fig1 = plt.figure(figsize=(14, 20))
            ax1 = fig1.add_subplot(5, 1, 1)
            ax2 = fig1.add_subplot(5, 1, 2)
            ax3 = fig1.add_subplot(5, 1, 3)
            ax4 = fig1.add_subplot(5, 1, 4)
            ax5 = fig1.add_subplot(5, 1, 5)

            ax1.plot(time_axis_cort, eeg[long_cort_start:long_cort_end])
            ax1.set_title('Raw Cortical (Expanded)')
            ax1.axvspan(start, end, color='red', alpha=0.3, label='seizure')
            ax2.plot(time_axis, eeg[plt_start:plt_end])
            ax2.set_title('Raw Cortical EEG')
            ax2.axvspan(start, end, color='red', alpha=0.3, label='seizure')
            ax2.set_ylabel('uV')
            ax3.plot(time_axis, lfp[plt_start:plt_end, best_rip_chan] + offset_rip, color = 'pink')
            ax3.set_title('Raw HPC LFP')
            ax3.set_xlabel('Time (s)')
            ax4.plot(time_axis, rip_env[plt_start:plt_end, best_rip_chan], color = 'green')
            ax4.axhline(y = 5, color = 'r', linestyle = '--', label = 'Ripple Threshold')
            ax4.set_title('100-250Hz Z-score of ripple channel')
            ax4.set_xlabel('Time (s)')
            ax4.set_ylabel('Z-score')
            for ch_idx, ch in enumerate(hip_ch):
                offset = ch_idx * offset_amt_rip
                ax5.plot(time_axis, rip_band[plt_start:plt_end, ch_idx] * 1 + offset)
            ax5.set_title('HPC Bandpass 100-250Hz')
            ax5.set_xlabel('Time (s)')

            for idx, (rip_start_samp, rip_end_samp, rip_chans) in enumerate(ripples):
                if rip_end_samp >= long_cort_start and rip_start_samp <= long_cort_end:
                    rip_start_sec = rip_start_samp / fs
                    rip_end_sec = rip_end_samp / fs
                    label = 'ripple' if idx == 0 else None
                    ax1.axvspan(rip_start_sec, rip_end_sec, color='green', alpha=0.3, label=label)
            fig1.suptitle(f'Seizure {i}')
            fig1.tight_layout()
            pdf.savefig(fig1)
            plt.close(fig1)
    print(f'PDF saved to {save_path}')
            

    