from scipy import signal

def filter_parallelization(channel_data, sos, apply_notch, notch_freqs):
    if apply_notch:
        for freqs in notch_freqs:
            b, a = signal.iirnotch(w0 = freqs, Q = 10, fs = 30000)
            notch_sos = signal.tf2sos(b,a)
            channel_data = signal.sosfiltfilt(notch_sos, channel_data, axis = 0)
    lfp_padded = signal.sosfiltfilt(sos, channel_data, axis = 0)
    return lfp_padded






