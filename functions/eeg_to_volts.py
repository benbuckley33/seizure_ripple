def eeg_to_volts(eeg):
    counts_to_volts = 5 / 32768
    amp_gain = 2000
    eeg_microvolts = eeg * counts_to_volts / amp_gain * 1e6
    return eeg_microvolts