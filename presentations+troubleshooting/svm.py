"""
One-class SVM: do ictal ripples fall outside the distribution of non-ictal ripples?

Pipeline
  1. Per animal: use a manually chosen channel, filter once, extract per-ripple features
  2. Z-score every feature per recording (reference = that recording's non-ictal ripples)
  3. Leave-one-recording-out: train OCSVM on non-ictal ripples of the other recordings,
     score all ripples (non-ictal + ictal) of the held-out recording
  4. Compare held-out non-ictal vs ictal scores (AUROC, Mann-Whitney), plot
  5. Repeat without duration-related features to check duration isn't driving anything
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, hilbert
from scipy.signal.windows import dpss
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 10,       # points; check legibility after placing in Word
    "svg.fonttype": "none" # keep SVG labels as editable text
})
# ==========================================================================================
# Config
# ==========================================================================================
ANIMAL_IDS = ['E023', 'E075', 'E078']
FS = 1000
BASE = '/media/ben4X/(E)HPC_Acute/Processed'
OUT_DIR = 'svm_output'

# FILL THESE IN.
#   n_channels: the channel count used when the LFP memmap was written (its shape[1])
#   channel:    absolute index into the full LFP array, i.e. what you'd pass to lfp[:, channel]
LFP_INFO = {
    'E023': dict(n_channels=385, channel=158),
    'E075': dict(n_channels=385, channel=185),
    'E078': dict(n_channels=385, channel=158),
}

SEIZURE_CLASSES = [1, 2]
RIPPLE_BAND = (100, 250)      # match your detection band
SPEC_HIGHPASS = 50           # highpass for the spectrum signal (keeps spike-wave energy out)
N_FREQ_BINS = 12             # bins across RIPPLE_BAND
PAD_MS = 10                  # padding around each event for the spectrum
LINE_NOISE_FREQS = (60, 120, 180, 240)   # notched in every animal (E075 has 60 Hz contamination)

NU = 0.05
GAMMA = 'scale'

PSD_COLS = [f'psd_{i}' for i in range(N_FREQ_BINS)]
SCALAR_COLS = ['log_duration', 'log_peak_env', 'log_rise', 'log_decay']

# The cache filename includes the channels used, so changing a channel automatically
# forces re-extraction (bump the "v2" if you change the feature extraction itself).
_ch_tag = '_'.join(str(LFP_INFO[a]['channel']) for a in ANIMAL_IDS)
CACHE = os.path.join(OUT_DIR, f'ripple_features_v2_ch{_ch_tag}.pkl')


# ==========================================================================================
# Loading
# ==========================================================================================
def load_lfp(animal):
    info = LFP_INFO[animal]
    assert info['n_channels'] is not None and info['channel'] is not None, \
        f'Fill in LFP_INFO for {animal} (n_channels and channel) at the top of the script'
    path = f'{BASE}/{animal}/{animal}_lfp.npy'
    n_samples = os.path.getsize(path) // (4 * info['n_channels'])    # float32 = 4 bytes
    return np.memmap(path, dtype='float32', mode='r', shape=(n_samples, info['n_channels']))


# ==========================================================================================
# Signal helpers
# ==========================================================================================
def remove_line_noise(x, freqs=LINE_NOISE_FREQS, q=30):
    for f in freqs:
        b, a = iirnotch(f, q, fs=FS)
        x = filtfilt(b, a, x)
    return x


def bandpass(x, lo, hi, order=4):
    sos = butter(order, [lo, hi], btype='band', fs=FS, output='sos')
    return sosfiltfilt(sos, x)


def highpass(x, cut, order=4):
    sos = butter(order, cut, btype='high', fs=FS, output='sos')
    return sosfiltfilt(sos, x)


def multitaper_logpsd(x, nw=2.0, k=3, nfft=512):
    """Multitaper log10 PSD of a short snippet, zero-padded to nfft for a smooth freq grid."""
    n = len(x)
    tapers = dpss(n, nw, Kmax=k)                              # (k, n)
    spec = np.fft.rfft(tapers * (x - x.mean()), n=nfft, axis=1)
    psd = (np.abs(spec) ** 2).mean(axis=0) / FS
    freqs = np.fft.rfftfreq(nfft, 1 / FS)
    return freqs, np.log10(psd + 1e-20)


def binned_logpsd(x, edges):
    freqs, lp = multitaper_logpsd(x)
    out = np.empty(len(edges) - 1)
    for i in range(len(edges) - 1):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        out[i] = lp[m].mean()
    return out


# ==========================================================================================
# Labeling
# ==========================================================================================
def label_ripple(s, e, seizures):
    """'ictal' if fully inside a seizure, 'straddle' if it overlaps a boundary, else 'nonictal'."""
    t0, t1 = s / FS, e / FS                                   # samples -> seconds
    if any(t0 >= a and t1 <= b for a, b in seizures):
        return 'ictal'
    if any(t0 < b and t1 > a for a, b in seizures):
        return 'straddle'
    return 'nonictal'


# ==========================================================================================
# Per-animal feature extraction
# ==========================================================================================
def extract_animal(animal):
    sz = np.load(f'{BASE}/{animal}/seizures.npy', allow_pickle=True).item()
    m = np.isin(sz['class'], SEIZURE_CLASSES)
    seizures = list(zip(sz['start_sec'][m], sz['end_sec'][m]))
    ripples = np.load(f'{BASE}/{animal}/ripples.npy', allow_pickle=True)

    lfp = load_lfp(animal)                                    # (samples, channels)
    ch = LFP_INFO[animal]['channel']                          # absolute channel index
    print(f'{animal}: using channel {ch}')

    # filter the whole channel ONCE, then slice events (avoids edge artifacts on short snippets)
    x = remove_line_noise(np.asarray(lfp[:, ch], dtype=np.float64))
    rip = bandpass(x, *RIPPLE_BAND)
    env = np.abs(hilbert(rip))
    spec_sig = highpass(x, SPEC_HIGHPASS)

    # sanity check on the channel: ripple-band envelope inside detected ripples vs. typical
    # level. Should be well above 1 (several-fold) on a good ripple channel.
    spans = [(int(s), int(e)) for s, e, _ in ripples[:500] if int(e) > int(s)]
    inside = np.concatenate([env[s:e] for s, e in spans])
    print(f'{animal}: ripple/baseline envelope ratio = {inside.mean() / np.median(env):.2f}')

    edges = np.linspace(RIPPLE_BAND[0], RIPPLE_BAND[1], N_FREQ_BINS + 1)
    pad = int(PAD_MS * FS / 1000)

    rows, n_straddle, n_skipped = [], 0, 0
    for s, e, _ in ripples:
        s, e = int(s), int(e)
        if e <= s or s - pad < 0 or e + pad > len(x):
            n_skipped += 1
            continue
        label = label_ripple(s, e, seizures)
        if label == 'straddle':
            n_straddle += 1
            continue

        seg_env = env[s:e]
        peak_idx = int(np.argmax(seg_env))
        row = {
            'animal': animal,
            'ictal': label == 'ictal',
            'start_samp': s,
            'end_samp': e,
            'duration': (e - s) / FS,
            'peak_env': seg_env.max(),
            'rise_time': peak_idx / FS,
            'decay_time': (len(seg_env) - peak_idx) / FS,
        }
        psd = binned_logpsd(spec_sig[s - pad:e + pad], edges)
        for i, v in enumerate(psd):
            row[f'psd_{i}'] = v
        rows.append(row)

    print(f'{animal}: kept {len(rows)} ripples, dropped {n_straddle} straddling a seizure '
          f'boundary and {n_skipped} at array edges/invalid')
    return pd.DataFrame(rows)


def add_transformed(df):
    df = df.copy()
    df['log_duration'] = np.log(df['duration'])
    df['log_peak_env'] = np.log(df['peak_env'])
    df['log_rise'] = np.log(df['rise_time'] + 1e-3)
    df['log_decay'] = np.log(df['decay_time'] + 1e-3)
    return df


# ==========================================================================================
# Normalization + leave-one-recording-out OCSVM
# ==========================================================================================
def zscore_per_animal(df, cols):
    """Z-score each feature within a recording, using only that recording's non-ictal ripples."""
    out = df.copy()
    for animal, g in df.groupby('animal'):
        ref = g.loc[~g['ictal'], cols]
        mu = ref.mean()
        sd = ref.std(ddof=0).replace(0, 1)
        out.loc[g.index, cols] = (g[cols] - mu) / sd
    return out


def run_loro(df, feat_cols, nu=NU, gamma=GAMMA):
    dfz = zscore_per_animal(df, feat_cols)
    dfz['score'] = np.nan
    for held in ANIMAL_IDS:
        train = dfz[(dfz['animal'] != held) & (~dfz['ictal'])]
        test = dfz[dfz['animal'] == held]
        model = OneClassSVM(kernel='rbf', nu=nu, gamma=gamma).fit(train[feat_cols].values)
        dfz.loc[test.index, 'score'] = model.decision_function(test[feat_cols].values)
    return dfz


def sweep(df, feat_cols):
    """Sanity check for nu/gamma using held-out NORMALS only (never look at ictal here).
    The fraction of held-out non-ictal ripples flagged as outliers should be near nu;
    much higher means the boundary is overfit to the training recordings."""
    base_gamma = 1.0 / len(feat_cols)        # what gamma='scale' works out to for z-scored data
    print('\nHeld-out non-ictal outlier rate (want ~ nu):')
    for nu in (0.01, 0.05, 0.10):
        for mult in (0.25, 1, 4):
            dfz = run_loro(df, feat_cols, nu=nu, gamma=base_gamma * mult)
            rate = (dfz.loc[~dfz['ictal'], 'score'] < 0).mean()
            print(f'  nu={nu:.2f}  gamma={base_gamma * mult:.4f}  outlier rate={rate:.3f}')


# ==========================================================================================
# Evaluation + plots
# ==========================================================================================
def evaluate(dfz, tag):
    ictal = dfz['ictal'].values
    score = dfz['score'].values
    print(f'\n=== {tag} ===')
    print(f'n non-ictal = {(~ictal).sum()}, n ictal = {ictal.sum()}')
    print(f'outlier rate (score<0): non-ictal {(score[~ictal] < 0).mean():.3f}, '
          f'ictal {(score[ictal] < 0).mean():.3f}')
    # low score = more anomalous, so anomaly score = -score
    auc = roc_auc_score(ictal.astype(int), -score)
    _, p = mannwhitneyu(score[ictal], score[~ictal], alternative='less')
    print(f'pooled AUROC = {auc:.3f}, Mann-Whitney (ictal < non-ictal) p = {p:.4f}')
    for animal, g in dfz.groupby('animal'):
        if g['ictal'].sum() > 0 and (~g['ictal']).sum() > 0:
            a = roc_auc_score(g['ictal'].astype(int), -g['score'])
            print(f'  {animal}: AUROC = {a:.3f} (n ictal = {g["ictal"].sum()})')
        else:
            print(f'  {animal}: no ictal ripples, AUROC undefined')


plt.rcParams['svg.fonttype'] = 'none'    # keeps text as editable text in the SVG (put near the imports)

def plot_results(dfz, feat_cols, tag):
    ictal = dfz['ictal'].values
    score = dfz['score'].values
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    bins = np.linspace(score.min(), score.max(), 40)
    ax.hist(score[~ictal], bins=bins, density=True, alpha=0.6, label='non-ictal (held out)')
    ax.hist(score[ictal], bins=bins, density=True, alpha=0.6, label='ictal')
    ax.axvline(0, color='k', ls='--', lw=1)
    ax.set_xlabel('OCSVM decision score (<0 = outside boundary)')
    ax.set_ylabel('density')
    ax.set_title(f'Held-out scores ({tag})')
    ax.legend()

    ax = axes[1]
    pca = PCA(n_components=2).fit(dfz.loc[~dfz['ictal'], feat_cols].values)
    var = pca.explained_variance_ratio_ * 100
    print(f'{tag}: PC1 explains {var[0]:.1f}% and PC2 {var[1]:.1f}% of variance '
          f'({var.sum():.1f}% total)')
    Z = pca.transform(dfz[feat_cols].values)
    sc = ax.scatter(Z[~ictal, 0], Z[~ictal, 1], c=score[~ictal], s=6, cmap='viridis',
                    rasterized=True)
    ax.scatter(Z[ictal, 0], Z[ictal, 1], facecolors='none', edgecolors='red', s=40,
               label='ictal')
    plt.colorbar(sc, ax=ax, label='decision score')
    ax.set_xlabel(f'PC1 ({var[0]:.1f}% of variance)')
    ax.set_ylabel(f'PC2 ({var[1]:.1f}% of variance)')
    ax.set_title('PCA of features (colored by held-out score)')
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f'ocsvm_{tag}.png'), dpi=200)
    fig.savefig(os.path.join(OUT_DIR, f'ocsvm_{tag}.svg'))

    plt.show()

# ==========================================================================================
# Main
# ==========================================================================================
if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)

    if os.path.exists(CACHE):
        print(f'Loading cached features from {CACHE}')
        df = pd.read_pickle(CACHE)
    else:
        df = pd.concat([extract_animal(a) for a in ANIMAL_IDS], ignore_index=True)
        df.to_pickle(CACHE)

    df = add_transformed(df)
    print(df.groupby(['animal', 'ictal']).size().unstack(fill_value=0))

    feature_sets = {
        'all_features': PSD_COLS + SCALAR_COLS,
        # rise/decay time are tied to duration, so drop all three for the ablation
        'no_duration': PSD_COLS + ['log_peak_env'],
    }

    sweep(df, feature_sets['all_features'])

    for tag, cols in feature_sets.items():
        dfz = run_loro(df, cols)
        evaluate(dfz, tag)
        plot_results(dfz, cols, tag)