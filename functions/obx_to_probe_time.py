import numpy as np

def load_clock_map(catgt_dir, run_name):
    obx = np.loadtxt(f'{catgt_dir}/{run_name}_tcat.obx0.obx.xd_12_6_500.txt')
    probe = np.loadtxt(f'{catgt_dir}/obx_edges_in_probe_time.txt')
    if len(obx) != len(probe):
        raise ValueError(f'Edge count mismatch: {len(obx)} vs {len(probe)}')
    return obx, probe

def obx_to_probe_time(t, obx_edges, probe_edges):
    t = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.interp(t, obx_edges, probe_edges)
    lo, hi = t < obx_edges[0], t > obx_edges[-1]
    out[lo] = probe_edges[0] + (t[lo] - obx_edges[0])    
    out[hi] = probe_edges[-1] + (t[hi] - obx_edges[-1])
    return out