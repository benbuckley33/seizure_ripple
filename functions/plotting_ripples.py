from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

def plot_ripples(
            raw_hpc,
            ripple_band,
            ripple_envelope,
            ripple_times,
            save_path,
            ripple_std,
            ripple_window=2000,
            fs=1000,
            ):
        
        print(f'Plotting example ripples...')
        

        offset_amt = 10
        indices = np.random.choice(len(ripple_times), min(len(ripple_times), 500), replace = False)
        ripples = [ripple_times[i] for i in indices]
        with PdfPages(save_path + '/detected_ripples.pdf') as pdf:
            for ev in ripples:
                start, end = ev[0], ev[1]
                start, end = int(start), int(end)
                start_idx = round(int(start - (ripple_window / 2)))
                end_idx = round(int(start + (ripple_window / 2)))
                x_start = start_idx / fs
                x_end = end_idx / fs
                time_axis = np.linspace(x_start, x_end, ripple_window)
                max_amp = []
                for ch in range(ripple_band.shape[1]):
                    max_amp.append(np.mean(np.abs(ripple_band[start:end, ch])))
                best_channel = np.argmax(max_amp)

                fig = plt.figure(figsize=(8, 20))
                ax1 = fig.add_subplot(5, 1, 1)
                ax1.plot(time_axis, raw_hpc[start_idx:end_idx, best_channel], color='#2196f3')
                ax1.set_title('Raw HPC LFP')
                ax1.set_ylabel('uV')
                ax2 = fig.add_subplot(5, 1, 2)
                ax2.plot(time_axis, ripple_band[start_idx:end_idx, best_channel], color='#0d47a1')
                ax2.set_title('HPC Bandpass (100-250Hz)')
                ax2.set_ylabel('uV')
                ax3 = fig.add_subplot(5, 1, 3)
                ax3.plot(time_axis, ripple_envelope[start_idx:end_idx, best_channel], color='#26c6da')
                ax3.axhline(ripple_std, color='r', linestyle='--', label='Ripple threshold')
                ax3.set_title('Ripple band z-score')
                ax3.set_ylabel('Z-score')
                ax3.set_xlabel('Time (s)')
                ax4 = fig.add_subplot(5, 1, 4)
                ax5 = fig.add_subplot(5, 1, 5)
                window_data = raw_hpc[start_idx:end_idx, :]
                spacing = np.std(window_data) * 0.6
                
                for ch in range(raw_hpc.shape[1]):
                    offset_raw = ch * spacing
                    offset_band = ch * offset_amt
                    ax4.plot(time_axis, raw_hpc[start_idx:end_idx, ch] +  offset_raw)
                    ax4.set_title('Raw LFP')
                    ax4.set_xlabel('Time (s)')
                    ax5.plot(time_axis, ripple_band[start_idx:end_idx, ch] + offset_band)
                    ax5.set_title('HPC Bandpass (100-250Hz)')
                    ax5.set_xlabel('Time (s)')
                for rips in range(len(ripple_times)):
                    if ripple_times[rips][0] >= start_idx and ripple_times[rips][1] <= end_idx:
                        ax1.axvspan((ripple_times[rips][0] / fs), (ripple_times[rips][1] / fs), facecolor='green', alpha=0.5)
                        ax2.axvspan((ripple_times[rips][0] / fs), (ripple_times[rips][1] / fs), facecolor='green', alpha=0.5)
                        ax3.axvspan((ripple_times[rips][0] / fs), (ripple_times[rips][1] / fs), facecolor='green', alpha=0.5)

                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
                
        print(f'Plotting done!')
        print('=' * 100)
                