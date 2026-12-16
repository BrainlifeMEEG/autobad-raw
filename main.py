"""
Automatically detect bad channels and annotate artifacted segments in MEG/EEG raw data.

Runs a set of detectors on continuous data:

- channel-wise, on a band-passed copy (``filter``): ``flat`` (sliding-window
  peak-to-peak below a threshold), ``ptp`` (sliding-window peak-to-peak above a
  threshold) and ``steps`` (sample-to-sample jumps far above the channel's median);
- ``muscle``: z-scored high-frequency envelope averaged across channels
  (the algorithm of ``mne.preprocessing.annotate_muscle_zscore``, computed in
  channel chunks to bound memory);
- ``lof``: local outlier factor across channels (``find_bad_channels_lof``),
  computed outside segments already marked bad;
- ``blink`` / ``cardiac``: ``find_eog_events`` / ``find_ecg_events``.

A brief event does not condemn a channel: for flat/ptp/steps a channel is only
marked bad when the time it is flagged covers at least ``bad_percent`` % of the
recording; otherwise its flagged segments are annotated (one annotation for all
channels, labelled per detector). Channels that end up bad, including those that
were already bad in the input, do not produce annotations. Blinks and heartbeats
are annotated as events (labels ``blink`` / ``cardiac`` by default, which MNE does
not treat as bad) and never mark channels bad.

Inputs:
    - raw: Path to an MNE raw .fif file

Outputs:
    - out_dir/raw.fif: the input data (unfiltered) with bad channels in
      info['bads'] and the new annotations added
    - out_figs/*.png: per-detector diagnostic figures
    - out_report/report.html: MNE Report with one section per detector
    - product.json: per-detector summary and figures
"""

# Copyright (c) 2026 brainlife.io
#
# This app automatically marks bad channels and annotates artifacts in raw MEG/EEG data.
#
# Author: Maximilien Chaumon (https://github.com/dnacombo)

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'brainlife_utils'))

import numpy as np
import mne
import matplotlib.pyplot as plt
from scipy.ndimage import label as nd_label
from scipy.signal import hilbert
from scipy.fft import next_fast_len
from scipy.stats import zscore

from brainlife_utils import (
    load_config,
    require_config_keys,
    setup_matplotlib_backend,
    ensure_output_dirs,
    create_product_json,
    add_info_to_product,
    add_image_to_product,
    add_raw_info_to_product,
)

setup_matplotlib_backend()
mne.set_log_level('WARNING')

DATA_TYPES = ('mag', 'grad', 'eeg')
CHUNK = 32            # channels processed at once (memory bound)
SNIPPET_WIN = 2.0     # s, length of a signal excerpt in the figures
N_NEIGHBORS = 4       # neighbours drawn next to a flagged channel
N_SEGMENTS = 3        # excerpts per channel (columns)
MUSCLE_PAD = 0.2      # s around flat/ptp/steps segments left out of the muscle z-score
MAX_ROWS = 10         # channels illustrated per detector (rows)

DEFAULTS = {
    'picks': 'data',
    'exclude': '',
    'filter': '1,100',
    'window': 1.0,
    'min_duration': 0.05,
    'bad_percent': 30.0,
    'replace_previous': True,
    'flat_enabled': True, 'flat_label': 'BAD_flat',
    'flat_eeg': 1e-6, 'flat_mag': 1e-15, 'flat_grad': 1e-14,
    'ptp_enabled': True, 'ptp_label': 'BAD_ptp',
    'ptp_eeg': 500e-6, 'ptp_mag': 5e-12, 'ptp_grad': 5e-10,
    'steps_enabled': True, 'steps_label': 'BAD_step',
    'steps_factor': 50.0, 'steps_pad': 0.1,
    'muscle_enabled': True, 'muscle_label': 'BAD_muscle',
    'muscle_threshold': 5.0, 'muscle_filter_freq': '110,140', 'muscle_min_length_good': 0.2,
    'muscle_exclude_detected': True,
    'lof_enabled': False, 'lof_threshold': 1.5, 'lof_n_neighbors': 20,
    'blink_enabled': True, 'blink_label': 'blink', 'eog_channels': '', 'blink_duration': 0.5,
    'cardiac_enabled': False, 'cardiac_label': 'cardiac', 'ecg_channels': '',
}
LABEL_KEYS = ('flat_label', 'ptp_label', 'steps_label', 'muscle_label', 'blink_label',
              'cardiac_label')

product_items = []


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def _fail(message):
    """Report an error in product.json and on stderr, then exit cleanly."""
    print(f"ERROR: {message}", file=sys.stderr, flush=True)
    add_info_to_product(product_items, message, 'error')
    create_product_json(product_items)
    sys.exit(1)


def _get(config, key):
    """Config value, or the default when the key is absent or blank."""
    value = config.get(key)
    return DEFAULTS[key] if value is None else value


def _bool(config, key):
    value = _get(config, key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ('true', 'false'):
        return value.strip().lower() == 'true'
    _fail(f"'{key}' must be true or false, got {value!r}")


def _number(config, key, low=None, high=None, low_inclusive=False):
    value = _get(config, key)
    try:
        value = float(value)
    except (TypeError, ValueError):
        _fail(f"'{key}' must be a number, got {value!r}")
    if not np.isfinite(value):
        _fail(f"'{key}' must be finite, got {value!r}")
    if low is not None and (value < low or (value == low and not low_inclusive)):
        _fail(f"'{key}' must be {'>=' if low_inclusive else '>'} {low}, got {value}")
    if high is not None and value > high:
        _fail(f"'{key}' must be <= {high}, got {value}")
    return value


def _band(config, key):
    value = _get(config, key)
    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [p for p in str(value).replace('(', '').replace(')', '').split(',') if p.strip()]
    try:
        low, high = (float(p) for p in parts)
    except (TypeError, ValueError):
        _fail(f"'{key}' must be two frequencies 'low,high' in Hz, got {value!r}")
    if not (0 < low < high):
        _fail(f"'{key}' must satisfy 0 < low < high, got {value!r}")
    return low, high


def _names(config, key):
    value = _get(config, key)
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [p.strip() for p in str(value).split(',') if p.strip()]


def _label(config, key):
    value = str(_get(config, key)).strip()
    if not value:
        _fail(f"'{key}' must be a non-empty annotation label")
    return value


def parse_config(config):
    p = {k: _get(config, k) for k in ('picks',)}
    p['exclude'] = _names(config, 'exclude')
    p['filter'] = _band(config, 'filter')
    p['window'] = _number(config, 'window', low=0)
    p['min_duration'] = _number(config, 'min_duration', low=0, low_inclusive=True)
    p['bad_percent'] = _number(config, 'bad_percent', low=0, high=100)
    p['replace_previous'] = _bool(config, 'replace_previous')
    for det in ('flat', 'ptp', 'steps', 'muscle', 'lof', 'blink', 'cardiac'):
        p[f'{det}_enabled'] = _bool(config, f'{det}_enabled')
    for key in LABEL_KEYS:
        p[key] = _label(config, key)
    labels = [p[k] for k in LABEL_KEYS]
    if len(set(labels)) != len(labels):
        _fail(f"Annotation labels must be distinct, got {labels}")
    for t in DATA_TYPES:
        p[f'flat_{t}'] = _number(config, f'flat_{t}', low=0)
        p[f'ptp_{t}'] = _number(config, f'ptp_{t}', low=0)
    p['steps_factor'] = _number(config, 'steps_factor', low=1)
    p['steps_pad'] = _number(config, 'steps_pad', low=0, low_inclusive=True)
    p['muscle_threshold'] = _number(config, 'muscle_threshold', low=0)
    p['muscle_filter_freq'] = _band(config, 'muscle_filter_freq')
    p['muscle_min_length_good'] = _number(config, 'muscle_min_length_good', low=0,
                                          low_inclusive=True)
    p['muscle_exclude_detected'] = _bool(config, 'muscle_exclude_detected')
    p['lof_threshold'] = _number(config, 'lof_threshold', low=0)
    n_neighbors = _number(config, 'lof_n_neighbors', low=1)
    if n_neighbors != int(n_neighbors):
        _fail(f"'lof_n_neighbors' must be an integer, got {n_neighbors}")
    p['lof_n_neighbors'] = int(n_neighbors)
    p['eog_channels'] = _names(config, 'eog_channels')
    p['ecg_channels'] = _names(config, 'ecg_channels')
    p['blink_duration'] = _number(config, 'blink_duration', low=0, low_inclusive=True)
    return p


# --------------------------------------------------------------------------- #
# interval helpers (times in seconds from the first sample)
# --------------------------------------------------------------------------- #
def merge_intervals(intervals):
    """Merge overlapping (t0, t1, score) intervals; the score of a merge is the max."""
    out = []
    for t0, t1, s in sorted(intervals):
        if out and t0 <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], t1), max(out[-1][2], s))
        else:
            out.append((t0, t1, s))
    return out


def covered(intervals):
    return sum(t1 - t0 for t0, t1, _ in intervals)


def mask_to_intervals(mask, sfreq, score=None):
    """Runs of True samples -> (t0, t1, max score) intervals."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(a / sfreq, b / sfreq, float(np.max(score[a:b])) if score is not None else 0.0)
            for a, b in zip(starts, stops)]


def window_ptp(data, n_win):
    """Peak-to-peak of every channel in windows of n_win samples, half overlap."""
    n_times = data.shape[1]
    n_win = min(n_win, n_times)
    step = max(1, n_win // 2)
    starts = np.arange(0, n_times - n_win + 1, step)
    ptp = np.empty((data.shape[0], len(starts)))
    for k, s in enumerate(starts):
        ptp[:, k] = np.ptp(data[:, s:s + n_win], axis=1)
    return starts, n_win, ptp


# --------------------------------------------------------------------------- #
# channel-wise detectors
# --------------------------------------------------------------------------- #
def channel_detectors(raw_det, picks_by_type, p):
    """Return {detector: {channel: [(t0, t1, score), ...]}} for flat, ptp and steps."""
    sfreq = raw_det.info['sfreq']
    duration = raw_det.n_times / sfreq
    n_win = max(2, int(round(p['window'] * sfreq)))
    results = {d: {} for d in ('flat', 'ptp', 'steps') if p[f'{d}_enabled']}
    for ch_type, picks in picks_by_type.items():
        for c0 in range(0, len(picks), CHUNK):
            chunk = picks[c0:c0 + CHUNK]
            data = raw_det.get_data(picks=chunk)
            names = [raw_det.ch_names[i] for i in chunk]
            if 'flat' in results or 'ptp' in results:
                starts, n_eff, ptp = window_ptp(data, n_win)
            for det in ('flat', 'ptp'):
                if det not in results:
                    continue
                thr = p[f'{det}_{ch_type}']
                flagged = ptp < thr if det == 'flat' else ptp > thr
                for i, ch in enumerate(names):
                    ks = np.flatnonzero(flagged[i])
                    score = (lambda k: float(thr / max(ptp[i, k], 1e-30))) if det == 'flat' \
                        else (lambda k: float(ptp[i, k]))
                    results[det][ch] = merge_intervals(
                        [(starts[k] / sfreq, (starts[k] + n_eff) / sfreq, score(k)) for k in ks])
            if 'steps' in results:
                dx = np.abs(np.diff(data, axis=1))
                med = np.median(dx, axis=1)
                pad = p['steps_pad']
                for i, ch in enumerate(names):
                    if med[i] <= 0:     # constant channel: no meaningful jump ratio
                        results['steps'][ch] = []
                        continue
                    ratio = dx[i] / med[i]
                    idx = np.flatnonzero(ratio > p['steps_factor'])
                    results['steps'][ch] = merge_intervals(
                        [(max(0.0, (k + 1) / sfreq - pad), min(duration, (k + 1) / sfreq + pad),
                          float(ratio[k])) for k in idx])
            del data
    return results


def muscle_scores(raw, picks, band, exclude=()):
    """z-scored band envelope summed across channels (MNE's annotate_muscle_zscore),
    computed in chunks of channels. Returns scores with NaN on already-bad segments
    and on the ``exclude`` intervals (seconds from the first sample), which are left
    out of the z-score as well."""
    sfreq = raw.info['sfreq']
    keep = ~np.isnan(raw.get_data(picks=picks[:1], reject_by_annotation='NaN')[0])
    for t0, t1 in exclude:
        keep[max(0, int(np.floor(t0 * sfreq))):int(np.ceil(t1 * sfreq)) + 1] = False
    if not keep.any():
        return np.full(raw.n_times, np.nan)
    n_fft = next_fast_len(raw.n_times)
    total = np.zeros(int(keep.sum()))
    for c0 in range(0, len(picks), CHUNK):
        data = raw.get_data(picks=picks[c0:c0 + CHUNK])
        data = mne.filter.filter_data(data, sfreq, band[0], band[1], fir_design='firwin',
                                      pad='reflect_limited', verbose='error')
        env = np.abs(hilbert(data, N=n_fft, axis=-1))[:, :raw.n_times]
        del data
        total += zscore(env[:, keep], axis=1).sum(axis=0)
        del env
    total /= np.sqrt(len(picks))
    total = mne.filter.filter_data(total, sfreq, None, 4, verbose='error')
    scores = np.full(raw.n_times, np.nan)
    scores[keep] = total
    return scores


def muscle_mask(scores, threshold, sfreq, min_length_good):
    mask = np.nan_to_num(scores, nan=-np.inf) > threshold
    comps, n = nd_label(~mask)
    min_samps = min_length_good * sfreq
    for c in range(1, n + 1):
        idx = np.flatnonzero(comps == c)
        if len(idx) < min_samps:
            mask[idx] = True
    return mask


def adapt_muscle_band(band, sfreq):
    """Move the band under Nyquist if needed. Returns (band or None, message or None)."""
    nyq = sfreq / 2.0
    if band[1] < 0.9 * nyq:
        return band, None
    high = float(np.floor(0.9 * nyq))
    low = high - 30.0
    if low < 60.0:
        return None, (f"muscle: skipped, the sampling rate ({sfreq:g} Hz) leaves no band of "
                      f"30 Hz above 60 Hz below Nyquist (requested {band[0]:g}-{band[1]:g} Hz)")
    return (low, high), (f"muscle: requested band {band[0]:g}-{band[1]:g} Hz is too close to "
                         f"Nyquist ({nyq:g} Hz); using {low:g}-{high:g} Hz instead")


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _positions(info, picks):
    pos = np.array([info['chs'][i]['loc'][:3] for i in picks])
    ok = np.isfinite(pos).all(axis=1) & (np.abs(pos).sum(axis=1) > 0)
    return pos if ok.all() else None


def neighbors(info, picks, ch_idx, n):
    """Indices (into info) of the n channels of picks closest to ch_idx."""
    others = [i for i in picks if i != ch_idx]
    pos = _positions(info, [ch_idx] + others)
    if pos is None:
        k = picks.index(ch_idx) if ch_idx in picks else 0
        return [i for i in picks[max(0, k - n // 2):k + n // 2 + 1] if i != ch_idx][:n]
    d = np.linalg.norm(pos[1:] - pos[0], axis=1)
    return [others[j] for j in np.argsort(d)[:n]]


def plot_percent(ax, names, pct, rejected, annotated, bad_percent, title):
    colors = ['crimson' if c in rejected else 'darkorange' if c in annotated else '0.6'
              for c in names]
    ax.bar(np.arange(len(names)), pct, color=colors, width=1.0)
    ax.axhline(bad_percent, color='crimson', ls='--', lw=1)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(0, max(100 * 1.02, 1))
    ax.set_ylabel('% of time flagged')
    ax.set_xlabel('channel index')
    ax.set_title(title, fontsize=9)


def plot_snippets(fig, gs, raw_det, rows, picks_of):
    """rows: [(channel, [(t0, t1, text), ...])]; one row per channel."""
    sub = gs.subgridspec(len(rows), N_SEGMENTS)
    t_max = raw_det.times[-1]
    for r, (ch, segs) in enumerate(rows):
        ch_idx = raw_det.ch_names.index(ch)
        neigh = neighbors(raw_det.info, picks_of(ch_idx), ch_idx, N_NEIGHBORS)
        for c in range(N_SEGMENTS):
            ax = fig.add_subplot(sub[r, c])
            if c >= len(segs):
                ax.axis('off')
                continue
            t0, t1, text = segs[c]
            mid = (t0 + t1) / 2
            w0 = max(0.0, min(mid - SNIPPET_WIN / 2, t_max - SNIPPET_WIN))
            w1 = min(t_max, w0 + SNIPPET_WIN)
            data, times = raw_det.get_data(picks=neigh + [ch_idx], tmin=w0, tmax=w1,
                                           return_times=True)
            data = data - data.mean(axis=1, keepdims=True)
            spread = np.max(np.ptp(data, axis=1)) or 1.0
            for k in range(len(neigh)):
                ax.plot(times, data[k] + (k + 1) * spread, color='0.6', lw=0.5)
            ax.plot(times, data[-1], color='crimson', lw=0.7)
            ax.axvspan(max(t0, w0), min(t1, w1), color='crimson', alpha=0.12)
            ax.set_yticks([])
            ax.tick_params(labelsize=6)
            ax.set_title(f"{ch} {text}", fontsize=7)


def save_fig(fig, name):
    path = os.path.join('out_figs', f'{name}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    return path


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
ensure_output_dirs('out_dir', 'out_figs', 'out_report')
config = load_config()
require_config_keys(config, ['raw'])
p = parse_config(config)

try:
    raw = mne.io.read_raw_fif(config['raw'], preload=True, verbose='error')
except Exception as exc:  # noqa: BLE001 - reported cleanly
    _fail(f"Could not read raw file {config['raw']!r}: {exc}")
sfreq = raw.info['sfreq']
duration = raw.n_times / sfreq
t_off = raw.first_time if raw.annotations.orig_time is not None else 0.0
add_raw_info_to_product(product_items, raw)

# ---- channels to analyse
if str(p['picks']).strip().lower() == 'data':
    picks = list(mne.pick_types(raw.info, meg=True, eeg=True, ref_meg=False, exclude=[]))
else:
    tokens = [t.strip() for t in str(p['picks']).split(',') if t.strip()]
    picks = set()
    types = raw.get_channel_types()
    for tok in tokens:
        if tok in DATA_TYPES:
            picks |= {i for i, t in enumerate(types) if t == tok}
        elif tok in raw.ch_names:
            picks.add(raw.ch_names.index(tok))
        else:
            _fail(f"'picks': {tok!r} is neither a channel type ({', '.join(DATA_TYPES)}) "
                  f"nor a channel name")
    picks = sorted(i for i in picks if types[i] in DATA_TYPES)
missing = [c for c in p['exclude'] if c not in raw.ch_names]
if missing:
    _fail(f"'exclude': channel(s) not found in the data: {missing}")
picks = [i for i in picks if raw.ch_names[i] not in p['exclude']]
if not picks:
    _fail("No MEG/EEG data channels to analyse (check 'picks' and 'exclude')")
if p['exclude']:
    add_info_to_product(product_items, f"Left out of detection (kept unchanged): {p['exclude']}")
types = raw.get_channel_types()
picks_by_type = {t: [i for i in picks if types[i] == t] for t in DATA_TYPES}
picks_by_type = {t: v for t, v in picks_by_type.items() if v}

def picks_of(ch_idx):
    return picks_by_type[types[ch_idx]]

# ---- previous annotations
labels = {p[k] for k in LABEL_KEYS}
base = raw.annotations
if p['replace_previous'] and len(base):
    drop = [i for i, d in enumerate(base.description) if d in labels]
    if drop:
        base = base.copy()
        base.delete(drop)
        add_info_to_product(product_items, f"Removed {len(drop)} annotation(s) from a "
                            f"previous run (labels {sorted(labels)})")
raw.set_annotations(base)
existing_bads = list(raw.info['bads'])

# ---- detection copy
l_freq, h_freq = p['filter']
if h_freq >= sfreq / 2:
    h_freq = None if l_freq >= 0.45 * sfreq else float(np.floor(0.45 * sfreq))
    add_info_to_product(product_items, f"filter: upper edge moved to {h_freq} Hz "
                        f"(below Nyquist, {sfreq / 2:g} Hz)", 'warning')
raw_det = raw.copy()
raw_det.info['bads'] = []
raw_det.filter(l_freq, h_freq, picks=picks, verbose='error')

summary = []          # (detector, message) lines for the log/report/product
sections = []         # (title, html, [figure paths])
new_annots = []       # (label, [(t0, t1)])
bad_by = {}           # channel -> detector

# ---- flat / ptp / steps: per channel, then decide
ch_results = channel_detectors(raw_det, picks_by_type, p)
pct = {det: {ch: 100 * covered(iv) / duration for ch, iv in res.items()}
       for det, res in ch_results.items()}
for det, res in ch_results.items():
    for ch in res:
        if pct[det][ch] >= p['bad_percent']:
            bad_by.setdefault(ch, det)
no_annot = set(bad_by) | set(existing_bads)
for det, res in ch_results.items():
    label = p[f'{det}_label']
    rejected = {ch for ch in res if pct[det][ch] >= p['bad_percent']}
    annotated = {ch for ch in res if pct[det][ch] > 0 and ch not in no_annot}
    segs = merge_intervals([iv for ch in annotated for iv in res[ch]])
    segs = [s for s in segs if s[1] - s[0] >= p['min_duration']]
    new_annots.append((label, [(s[0], s[1]) for s in segs]))
    total = covered(segs)
    msg = (f"{det}: {len(rejected)} channel(s) marked bad {sorted(rejected)}; "
           f"{len(annotated)} channel(s) annotated only; {len(segs)} segment(s) labelled "
           f"'{label}' ({total:.1f} s, {100 * total / duration:.1f} % of the recording)")
    summary.append(msg)

    # figure: % flagged per channel (one axis per type) + excerpts of worst channels
    ranked = sorted([c for c in res if pct[det][c] > 0],
                    key=lambda c: (c not in rejected, -pct[det][c]))
    shown = ranked[:MAX_ROWS]
    n_types = len(picks_by_type)
    fig = plt.figure(figsize=(20, 2.2 * max(n_types, len(shown), 1)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.2])
    gs_left = gs[0].subgridspec(n_types, 1)
    for k, (t, tp) in enumerate(picks_by_type.items()):
        names = [raw.ch_names[i] for i in tp]
        plot_percent(fig.add_subplot(gs_left[k]), names, [pct[det][c] for c in names],
                     rejected, annotated, p['bad_percent'], f"{det} ({t})")
    if shown:
        fmt = {'flat': "thr/ptp x{:.0f}", 'ptp': "ptp {:.1e}", 'steps': "jump x{:.0f} median"}
        rows = []
        for ch in shown:
            worst = sorted(res[ch], key=lambda s: -s[2])[:N_SEGMENTS]
            rows.append((ch, [(s[0], s[1], fmt[det].format(s[2])) for s in worst]))
        plot_snippets(fig, gs[1], raw_det, rows, picks_of)
    else:
        ax = fig.add_subplot(gs[1])
        ax.axis('off')
        ax.text(0.5, 0.5, f"no channel flagged by {det}", ha='center', va='center')
    fig.suptitle(f"{det}: channel marked bad when flagged >= {p['bad_percent']:g} % of the "
                 f"time, otherwise segments labelled '{label}' (red: bad, orange: annotated)",
                 fontsize=9)
    path = save_fig(fig, f'autobad_{det}')
    plt.close(fig)
    cue = ""
    if len(ranked) > MAX_ROWS:
        cue = (f"<p><b>{len(ranked)} channels flagged: only the {MAX_ROWS} most flagged "
               f"(bad channels first) are illustrated.</b></p>")
    sections.append((f"{det} ({len(rejected)} bad, {len(segs)} segments)",
                     f"<p>{msg}</p>{cue}", [path]))

bad_set = set(existing_bads) | set(bad_by)

# ---- muscle
if p['muscle_enabled']:
    label = p['muscle_label']
    band, note = adapt_muscle_band(p['muscle_filter_freq'], sfreq)
    if note:
        add_info_to_product(product_items, note, 'warning')
    m_type = next((t for t in DATA_TYPES if t in picks_by_type), None)
    m_picks = [i for i in picks_by_type.get(m_type, []) if raw.ch_names[i] not in bad_set]
    if band is None or not m_picks:
        msg = note or "muscle: skipped, no good channel to analyse"
        summary.append(msg)
        sections.append(("muscle (skipped)", f"<p>{msg}</p>", []))
    else:
        # on the unfiltered data: the muscle band is above the detection filter
        # a jump or a large deflection is broadband and has energy in the muscle band:
        # leave the segments already labelled by flat/ptp/steps out of the z-score
        exclude = []
        if p['muscle_exclude_detected']:
            exclude = merge_intervals(
                [(max(0.0, t0 - MUSCLE_PAD), t1 + MUSCLE_PAD, 0.0)
                 for lab, segs in new_annots for t0, t1 in segs])
            exclude = [(s[0], s[1]) for s in exclude]
        scores = muscle_scores(raw, m_picks, band, exclude)
        mask = muscle_mask(scores, p['muscle_threshold'], sfreq, p['muscle_min_length_good'])
        segs = mask_to_intervals(mask, sfreq, np.nan_to_num(scores))
        new_annots.append((label, [(s[0], s[1]) for s in segs]))
        total = covered(segs)
        msg = (f"muscle: {len(segs)} segment(s) labelled '{label}' ({total:.1f} s, "
               f"{100 * total / duration:.1f} % of the recording; {m_type}, "
               f"{band[0]:g}-{band[1]:g} Hz, z > {p['muscle_threshold']:g}"
               + (f"; {covered([(a, b, 0) for a, b in exclude]):.1f} s already labelled by "
                  f"flat/ptp/steps left out" if exclude else "") + ")")
        summary.append(msg)
        examples = sorted(segs, key=lambda s: -s[2])[:N_SEGMENTS]
        fig = plt.figure(figsize=(16, 2.4 * max(1, len(examples))))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
        ax = fig.add_subplot(gs[0])
        ax.plot(raw.times, scores, color='0.3', lw=0.5)
        ax.axhline(p['muscle_threshold'], color='darkorange', ls='--', lw=1)
        for t0, t1, _ in segs:
            ax.axvspan(t0, t1, color='crimson', alpha=0.25)
        ax.set_xlabel('time (s)')
        ax.set_ylabel(f'muscle z-score ({m_type})')
        if examples:
            sub = gs[1].subgridspec(len(examples), 1)
            for k, (t0, t1, s) in enumerate(examples):
                ax2 = fig.add_subplot(sub[k])
                w0, w1 = max(0, t0 - 0.5), min(raw.times[-1], t1 + 0.5)
                data, times = raw_det.get_data(picks=m_picks, tmin=w0, tmax=w1,
                                               return_times=True)
                ax2.plot(times, data.T, color='0.3', lw=0.3, alpha=0.5)
                ax2.axvspan(t0, t1, color='crimson', alpha=0.15)
                ax2.set_title(f"{t0:.1f}-{t1:.1f} s (max z {s:.1f})", fontsize=7)
                ax2.tick_params(labelsize=6)
        fig.suptitle(f"muscle: segments labelled '{label}'", fontsize=9)
        path = save_fig(fig, 'autobad_muscle')
        plt.close(fig)
        sections.append((f"muscle ({len(segs)} segments)", f"<p>{msg}</p>", [path]))

# ---- lof (outside segments marked bad so far)
if p['lof_enabled']:
    bad_iv = [(t0, t1) for lab, ivs in new_annots if lab.upper().startswith('BAD')
              for t0, t1 in ivs]
    keep = np.ones(raw.n_times, bool)
    for t0, t1 in bad_iv:
        keep[int(t0 * sfreq):int(np.ceil(t1 * sfreq))] = False
    ex = ~np.isnan(raw_det.get_data(picks=picks[:1], reject_by_annotation='NaN')[0])
    keep &= ex
    msgs = []
    for t, tp in picks_by_type.items():
        good = [i for i in tp if raw.ch_names[i] not in bad_set]
        if len(good) <= p['lof_n_neighbors']:
            msgs.append(f"lof {t}: skipped, {len(good)} good channels <= n_neighbors")
            continue
        clean = raw_det.get_data(picks=good)[:, keep] if keep.sum() >= 10 * sfreq \
            else raw_det.get_data(picks=good)
        lof_raw = mne.io.RawArray(clean, mne.pick_info(raw_det.info, good), verbose='error')
        del clean
        found = mne.preprocessing.find_bad_channels_lof(
            lof_raw, threshold=p['lof_threshold'], n_neighbors=p['lof_n_neighbors'],
            verbose='error')
        for ch in found:
            bad_by.setdefault(ch, 'lof')
        msgs.append(f"lof {t}: {len(found)} channel(s) marked bad {sorted(found)}")
    bad_set = set(existing_bads) | set(bad_by)
    summary.extend(msgs)
    sections.append(("lof", "<p>" + "<br>".join(msgs) + "</p>", []))

# ---- blink / cardiac (events, never mark channels bad)
for det, kind in (('blink', 'eog'), ('cardiac', 'ecg')):
    if not p[f'{det}_enabled']:
        continue
    label = p[f'{det}_label']
    given = p['eog_channels'] if kind == 'eog' else p['ecg_channels']
    missing = [c for c in given if c not in raw.ch_names]
    if missing:
        _fail(f"'{kind}_channels': channel(s) not found in the data: {missing}")
    chs = given or [raw.ch_names[i] for i in
                    mne.pick_types(raw.info, exclude=[], **{kind: True})]
    if not chs:
        msg = (f"{det}: skipped, no {kind.upper()} channel in the data and "
               f"'{kind}_channels' is empty")
        summary.append(msg)
        sections.append((f"{det} (skipped)", f"<p>{msg}</p>", []))
        continue
    try:
        if kind == 'eog':
            events = mne.preprocessing.find_eog_events(raw, ch_name=chs, verbose='error')
        else:
            events = mne.preprocessing.find_ecg_events(raw, ch_name=chs[0],
                                                       verbose='error')[0]
    except Exception as exc:  # noqa: BLE001 - detector failure is reported, not fatal
        msg = f"{det}: detection failed on {chs} ({exc})"
        add_info_to_product(product_items, msg, 'warning')
        summary.append(msg)
        sections.append((f"{det} (failed)", f"<p>{msg}</p>", []))
        continue
    t_ev = (events[:, 0] - raw.first_samp) / sfreq
    dur = p['blink_duration'] if det == 'blink' else 0.0
    segs = [(max(0.0, t - dur / 2), min(duration, t + dur / 2)) for t in t_ev]
    new_annots.append((label, segs))
    rate = 60 * len(t_ev) / duration
    msg = f"{det}: {len(t_ev)} event(s) labelled '{label}' ({rate:.0f}/min) on {chs}"
    summary.append(msg)
    if det == 'blink' and (rate < 1 or rate > 60):
        add_info_to_product(product_items, f"{msg}: unusual blink rate, check the "
                            f"channel(s) used for detection", 'warning')
    paths = []
    if len(events) >= 2:
        try:
            ev = events.copy()
            ev[:, 2] = 1
            ref = chs[0]
            # image of the detection channel only (preloaded), average of the
            # data channels streamed without preloading (memory)
            ep = mne.Epochs(raw_det, ev, tmin=-0.5, tmax=0.5, picks=[ref],
                            baseline=(None, -0.3), reject_by_annotation=False,
                            preload=True, verbose='error')
            fig = ep.plot_image(picks=[ref], evoked=False, show=False,
                                vmin=lambda d: -np.percentile(np.abs(d), 95),
                                vmax=lambda d: np.percentile(np.abs(d), 95))[0]
            paths.append(save_fig(fig, f'autobad_{det}_image'))
            plt.close(fig)
            del ep
            evoked = mne.Epochs(raw_det, ev, tmin=-0.5, tmax=0.5, picks=picks,
                                baseline=(None, -0.3), reject_by_annotation=False,
                                preload=False, verbose='error').average()
            for t in picks_by_type:
                if _positions(raw.info, picks_by_type[t]) is None:
                    continue
                fig = evoked.plot_topomap(times=[-0.1, 0, 0.1], ch_type=t, show=False)
                paths.append(save_fig(fig, f'autobad_{det}_topo_{t}'))
                plt.close(fig)
        except Exception as exc:  # noqa: BLE001 - figure only
            add_info_to_product(product_items, f"{det}: figure failed ({exc})", 'warning')
    sections.append((f"{det} ({len(t_ev)} events)", f"<p>{msg}</p>", paths))

# ---- combine
final_bads = sorted(bad_set, key=raw.ch_names.index)
orig_time = raw.annotations.orig_time
onsets, durs, descs = [], [], []
for lab, segs in new_annots:
    for t0, t1 in segs:
        onsets.append(t0 + t_off)
        durs.append(t1 - t0)
        descs.append(lab)
new = mne.Annotations(onsets, durs, descs, orig_time=orig_time)
raw.set_annotations(base + new)
raw.info['bads'] = final_bads

# ---- overview figure: annotation timeline
fig, ax = plt.subplots(figsize=(14, 0.5 + 0.45 * max(1, len(new_annots))))
for k, (lab, segs) in enumerate(new_annots):
    for t0, t1 in segs:
        ax.broken_barh([(t0, max(t1 - t0, duration / 2000))], (k - 0.4, 0.8),
                       color='crimson' if lab.upper().startswith('BAD') else 'steelblue')
ax.set_yticks(range(len(new_annots)))
ax.set_yticklabels([f"{lab} ({len(s)})" for lab, s in new_annots], fontsize=8)
ax.set_xlim(0, duration)
ax.set_xlabel('time (s)')
ax.set_title("New annotations (red: labels MNE treats as bad by default)", fontsize=9)
timeline = save_fig(fig, 'autobad_timeline')
plt.close(fig)

del raw_det

# ---- save and check
out_path = os.path.join('out_dir', 'raw.fif')
raw.save(out_path, overwrite=True, verbose='error')
check = mne.io.read_raw_fif(out_path, verbose='error')
if len(check.annotations) < len(raw.annotations) or set(check.info['bads']) != set(final_bads):
    _fail("Saved file does not reload with the same annotations and bad channels")

# ---- report
bad_rows = "".join(f"<tr><td>{c}</td><td>{'input' if c in existing_bads else bad_by[c]}</td></tr>"
                   for c in final_bads) or "<tr><td colspan='2'><i>none</i></td></tr>"
bad_like = sorted({lab for lab, _ in new_annots if lab.upper().startswith('BAD')})
event_like = sorted({lab for lab, _ in new_annots if not lab.upper().startswith('BAD')})
report = mne.Report(title='Automatic bad channel and artifact detection', verbose='error')
report.add_html(
    title='Summary', tags=('summary',),
    html=("<p>" + "<br>".join(summary) + "</p>"
          f"<p>Labels MNE treats as bad by default (reject_by_annotation): {bad_like}. "
          f"Annotated as events only: {event_like}.</p>"
          f"<table><tr><th>bad channel</th><th>reason</th></tr>{bad_rows}</table>"))
report.add_image(timeline, title='Annotation timeline', tags=('timeline',))
for title, html, paths in sections:
    tag = title.split()[0]          # detector name
    report.add_html(title=title, html=html, section='detectors', tags=(tag,))
    for k, path in enumerate(paths):
        report.add_image(path, title=f"{title} - figure {k + 1}", section='detectors',
                         tags=(tag,))
psd_picks = [i for i in picks if raw.ch_names[i] not in final_bads]
psd_left_out = sorted(set(raw.ch_names[i] for i in picks) - set(raw.ch_names[i] for i in psd_picks))
try:
    if not psd_picks:
        raise ValueError("no good channel left")
    # whole recording, artifacts included: segments between BAD annotations can be
    # shorter than the Welch window
    fig = raw.compute_psd(picks=psd_picks, fmax=min(sfreq / 2, 150),
                          reject_by_annotation=False, verbose='error').plot(show=False)
    psd_note = ""
    if psd_left_out:
        psd_note = (f"{len(psd_left_out)} bad channel(s) left out of the PSD: "
                    f"{psd_left_out}")
        add_info_to_product(product_items, psd_note, 'warning')
    report.add_figure(fig, title='PSD (input data, good channels)', caption=psd_note or None,
                      tags=('psd',))
    plt.close(fig)
except Exception as exc:  # noqa: BLE001 - figure only
    add_info_to_product(product_items, f"PSD figure failed ({exc})", 'warning')
report.save(os.path.join('out_report', 'report.html'), overwrite=True, open_browser=False,
            verbose='error')

# ---- product
for line in summary:
    print(line)
    add_info_to_product(product_items, line)
add_info_to_product(product_items,
                    f"{len(final_bads)} bad channel(s) in total: {final_bads}; "
                    f"{len(new)} annotation(s) added", 'success')
add_image_to_product(product_items, 'Annotation timeline', filepath=timeline)
for title, _, paths in sections:
    for path in paths:
        add_image_to_product(product_items, title, filepath=path)
create_product_json(product_items)
