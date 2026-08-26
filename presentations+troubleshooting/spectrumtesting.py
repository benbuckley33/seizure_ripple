#This code was for troubleshooting some acute recordings (medial septum) with bad 60 hz noise in the units


import spikeinterface.full as si
import spikeinterface.preprocessing as spre
import spikeinterface.widgets as sw
import matplotlib.pyplot as plt
import numpy as np

# ============================================
# 1. LOAD YOUR DATA
# ============================================
print("Loading recording...")
# Replace with your actual recording path
recording = si.read_spikeglx('/media/ben2X/npx_data/medial_septum/ms1_magnus/seizure_movement4_g0_imec0', stream_id='imec0.ap')

# If you have already loaded sorting results:
# sorting = si.load_extractor('/path/to/your/sorting/output')

print(f"Recording: {recording.get_num_channels()} channels, {recording.get_num_frames()} frames")
print(f"Sampling rate: {recording.get_sampling_frequency()} Hz")

# ============================================
# 2. POWER SPECTRUM - Check 60 Hz contamination
# ============================================
# print("\nGenerating power spectrum...")
# fig, ax = plt.subplots(figsize=(12, 6))

# # Get a chunk of data from a few channels
# channel_ids = recording.channel_ids[:5]  # First 5 channels
# time_range = (10, 20)  # 10 seconds of data starting at 10s

# for i, channel_id in enumerate(channel_ids):
#     # Get trace
#     traces = recording.get_traces(
#         channel_ids=[channel_id],
#         start_frame=int(time_range[0] * recording.get_sampling_frequency()),
#         end_frame=int(time_range[1] * recording.get_sampling_frequency())
#     )
    
#     # Compute power spectrum
#     from scipy import signal
#     fs = recording.get_sampling_frequency()
#     freqs, psd = signal.welch(traces.flatten(), fs, nperseg=2048)
    
#     # Plot
#     ax.semilogy(freqs, psd, alpha=0.7, label=f'Channel {channel_id}')

# # Mark 60 Hz and harmonics
# for harmonic in [60, 120, 180, 240, 300, 360]:
#     ax.axvline(harmonic, color='red', linestyle='--', alpha=0.5, linewidth=1)
#     ax.text(harmonic, ax.get_ylim()[1]*0.5, f'{harmonic}Hz', 
#             rotation=90, va='bottom', fontsize=8, color='red')

# ax.set_xlabel('Frequency (Hz)', fontsize=12)
# ax.set_ylabel('Power Spectral Density', fontsize=12)
# ax.set_title('Power Spectrum - Check for 60 Hz contamination', fontsize=14)
# ax.legend()
# ax.grid(True, alpha=0.3)
# ax.set_xlim([0, 500])
# plt.tight_layout()
# plt.savefig('/home/ben/power_spectrum.png', dpi=150)
# print("Power spectrum saved to: power_spectrum.png")
# plt.close()
# for ('60 Hz contamination', fontsize=14):
# ax.legend()
# ax.grid(True, alpha=0.3)
# ax.set_xlim([0, 500])
# plt.tight_layout()
# plt.savefig('/home/ben/power_spectrum.png', dpi=150)
# print("Power spectrum saved to: power_spectrum.png")
# plt.close()

# ============================================
# 3. RAW TIMESERIES - Visual inspection
# ============================================
print("\nGenerating raw timeseries plot...")
fig = plt.figure(figsize=(15, 8))

# Plot first 10 channels, 2 seconds of data
n_channels_plot = min(10, recording.get_num_channels())
time_start = 10  # Start at 10 seconds
duration = 2  # 2 seconds

traces = recording.get_traces(
    channel_ids=recording.channel_ids[:n_channels_plot],
    start_frame=int(time_start * recording.get_sampling_frequency()),
    end_frame=int((time_start + duration) * recording.get_sampling_frequency())
)

time_vector = np.arange(traces.shape[0]) / recording.get_sampling_frequency() + time_start

# Plot with offset for each channel
offset = np.median(np.abs(traces)) * 8  # Spacing between channels
for i in range(n_channels_plot):
    plt.plot(time_vector, traces[:, i] + i * offset, linewidth=0.5, color='black')
    plt.text(time_start - 0.05, i * offset, f'Ch {recording.channel_ids[i]}', 
             va='center', ha='right', fontsize=8)

plt.xlabel('Time (s)', fontsize=12)
plt.ylabel('Channels', fontsize=12)
plt.title('Raw Timeseries - Look for rhythmic 60 Hz oscillations', fontsize=14)
plt.xlim([time_start, time_start + duration])
plt.tight_layout()
plt.savefig('/home/ben/raw_timeseries.png', dpi=150)
print("Raw timeseries saved to: raw_timeseries.png")
plt.close()

# ============================================
# 4. UNIT WAVEFORM + ISI - For suspicious units
# ============================================
print("\nTo plot unit waveforms and ISI, you need to provide the sorting output.")
print("Uncomment and modify the section below once you have sorting results:\n")

plot_unit_diagnostics = """
# Load sorting results
sorting = si.load_extractor('/media/ben3X/SPIKE_SORTING/MS/kilosort_output/recording1_with_notch_harmonics_2')

# Get a suspicious unit ID (one with 60 Hz ISI pattern)
unit_id = sorting.unit_ids[104]  # Change this to your suspicious unit

# Create figure with subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- Panel 1: Waveform ---
# Extract waveforms (you may need to compute this first)
we = si.extract_waveforms(recording, sorting, folder='/tmp/waveforms')
waveforms = we.get_waveforms(unit_id)
mean_waveform = np.mean(waveforms, axis=0)
axes[0].plot(mean_waveform)
axes[0].set_title(f'Unit {unit_id} - Mean Waveform')
axes[0].set_xlabel('Samples')
axes[0].set_ylabel('Amplitude (μV)')

# --- Panel 2: ISI Histogram ---
spike_train = sorting.get_unit_spike_train(unit_id)
spike_times = spike_train / sorting.get_sampling_frequency()
isis = np.diff(spike_times) * 1000  # Convert to milliseconds

axes[1].hist(isis, bins=100, range=(0, 50), color='blue', alpha=0.7)
# Mark 60 Hz period (16.67 ms)
axes[1].axvline(16.67, color='red', linestyle='--', linewidth=2, label='60 Hz period')
axes[1].axvline(33.33, color='red', linestyle='--', linewidth=2, alpha=0.5)
axes[1].set_xlabel('ISI (ms)')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Unit {unit_id} - ISI Histogram')
axes[1].legend()

# --- Panel 3: Autocorrelogram ---
from scipy import signal
max_lag = 100  # ms
bin_size = 1  # ms
correlogram, bins = np.histogram(isis, 
                                 bins=np.arange(0, max_lag, bin_size))
axes[2].bar(bins[:-1], correlogram, width=bin_size, color='green', alpha=0.7)
axes[2].axvline(16.67, color='red', linestyle='--', linewidth=2, label='60 Hz')
axes[2].set_xlabel('ISI (ms)')
axes[2].set_ylabel('Count')
axes[2].set_title(f'Unit {unit_id} - Autocorrelogram')
axes[2].set_xlim([0, 50])
axes[2].legend()

plt.tight_layout()
plt.savefig(f'/home/ben/unit_{unit_id}_diagnostics.png', dpi=150)
print(f"Unit diagnostics saved to: unit_{unit_id}_diagnostics.png")
"""

# ============================================
# 3. RAW TIMESERIES - Visual inspection
# ============================================
print("\nGenerating raw timeseries plot...")
fig = plt.figure(figsize=(15, 8))

# Plot first 10 channels, 2 seconds of data
n_channels_plot = min(10, recording.get_num_channels())
time_start = 10  # Start at 10 seconds
duration = 2  # 2 seconds

traces = recording.get_traces(
    channel_ids=recording.channel_ids[:n_channels_plot],
    start_frame=int(time_start * recording.get_sampling_frequency()),
    end_frame=int((time_start + duration) * recording.get_sampling_frequency())
)

time_vector = np.arange(traces.shape[0]) / recording.get_sampling_frequency() + time_start

# Plot with offset for each channel
offset = np.median(np.abs(traces)) * 8  # Spacing between channels
for i in range(n_channels_plot):
    plt.plot(time_vector, traces[:, i] + i * offset, linewidth=0.5, color='black')
    plt.text(time_start - 0.05, i * offset, f'Ch {recording.channel_ids[i]}', 
             va='center', ha='right', fontsize=8)

plt.xlabel('Time (s)', fontsize=12)
plt.ylabel('Channels', fontsize=12)
plt.title('Raw Timeseries - Look for rhythmic 60 Hz oscillations', fontsize=14)
plt.xlim([time_start, time_start + duration])
plt.tight_layout()
plt.savefig('/home/ben/raw_timeseries.png', dpi=150)
print("Raw timeseries saved to: raw_timeseries.png")
plt.close()

# ============================================
# 4. UNIT WAVEFORM + ISI - For suspicious units
# ============================================
print("\nPlotting unit waveforms and ISI...")

# Load sorting results
sorting = si.load_extractor('/media/ben3X/SPIKE_SORTING/MS/kilosort_output/recording1_with_notch_harmonics_2')

# Get a suspicious unit ID (one with 60 Hz ISI pattern)
unit_id = sorting.unit_ids[104]  # Change this to your suspicious unit

# Create figure with subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- Panel 1: Waveform ---
# Extract waveforms (you may need to compute this first)
we = si.extract_waveforms(recording, sorting, folder='/tmp/waveforms')
waveforms = we.get_waveforms(unit_id)
mean_waveform = np.mean(waveforms, axis=0)
axes[0].plot(mean_waveform)
axes[0].set_title(f'Unit {unit_id} - Mean Waveform')
axes[0].set_xlabel('Samples')
axes[0].set_ylabel('Amplitude (μV)')

# --- Panel 2: ISI Histogram ---
spike_train = sorting.get_unit_spike_train(unit_id)
spike_times = spike_train / sorting.get_sampling_frequency()
isis = np.diff(spike_times) * 1000  # Convert to milliseconds

axes[1].hist(isis, bins=100, range=(0, 50), color='blue', alpha=0.7)
# Mark 60 Hz period (16.67 ms)
axes[1].axvline(16.67, color='red', linestyle='--', linewidth=2, label='60 Hz period')
axes[1].axvline(33.33, color='red', linestyle='--', linewidth=2, alpha=0.5)
axes[1].set_xlabel('ISI (ms)')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Unit {unit_id} - ISI Histogram')
axes[1].legend()

# --- Panel 3: Autocorrelogram ---
from scipy import signal
max_lag = 100  # ms
bin_size = 1  # ms
correlogram, bins = np.histogram(isis, 
                                 bins=np.arange(0, max_lag, bin_size))
axes[2].bar(bins[:-1], correlogram, width=bin_size, color='green', alpha=0.7)
axes[2].axvline(16.67, color='red', linestyle='--', linewidth=2, label='60 Hz')
axes[2].set_xlabel('ISI (ms)')
axes[2].set_ylabel('Count')
axes[2].set_title(f'Unit {unit_id} - Autocorrelogram')
axes[2].set_xlim([0, 50])
axes[2].legend()

plt.tight_layout()
plt.savefig(f'/home/ben/unit_{unit_id}_diagnostics.png', dpi=150)
print(f"Unit diagnostics saved to: unit_{unit_id}_diagnostics.png")

print("\n" + "="*60)
print("INSTRUCTIONS:")
print("="*60)
print("1. Edit this script and replace '/path/to/your/recording' with your actual recording path")
print("2. Run: python diagnose_60hz.py")
print("3. Check the output plots:")
print("   - power_spectrum.png: Should show peaks at 60, 120, 180 Hz if contaminated")
print("   - raw_timeseries.png: Should show visible 60 Hz oscillations if severe")
print("4. Once you have sorting output, uncomment the unit diagnostics section")
print("="*60)