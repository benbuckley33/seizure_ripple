def npx_to_volts(lfp):
    Vmax = 0.62      # V, imAiRangeMax (npx meta file)
    Imax = 8192      # fixed, NP2.0 single-shank (probe type 21/24)
    gain = 80        # fixed, NP2.0 single-shank
    bits_to_volts = Vmax / Imax / gain
    lfp_microvolts = lfp * bits_to_volts * 1e6 
    return lfp_microvolts