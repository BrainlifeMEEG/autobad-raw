"""End-to-end tests for autobad-raw, using synthetic recordings only."""

import datetime
import json
import os
import subprocess
import sys

import mne
import numpy as np
import pytest

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
N_EEG = 32
DURATION = 120.0
FLAT_CH = 5           # flat for the whole recording -> bad
BRIEF_FLAT_CH = 7     # flat for 3 s -> annotated only
STEP_CH = 10          # pop-off at 40 s
BLINK_TIMES = np.arange(10.0, 115.0, 4.0)


def make_raw(path, sfreq=500.0, first_samp=1000, meas_date=True):
    rng = np.random.default_rng(0)
    mont = mne.channels.make_standard_montage('standard_1020')
    names = mont.ch_names[:N_EEG] + ['EOG1']
    info = mne.create_info(names, sfreq, ['eeg'] * N_EEG + ['eog'])
    n = int(DURATION * sfreq)
    t = np.arange(n) / sfreq
    data = rng.standard_normal((N_EEG + 1, n)) * 10e-6
    data[FLAT_CH] = 0.0
    sl = slice(int(60 * sfreq), int(63 * sfreq))
    data[BRIEF_FLAT_CH, sl] = data[BRIEF_FLAT_CH, sl].mean()
    # pop-off: a 2 mV jump lasting 0.5 s
    data[STEP_CH, int(40 * sfreq):int(40.5 * sfreq)] += 2e-3
    # muscle burst at 80-81 s on every EEG channel (only if representable)
    if sfreq > 300:
        burst = slice(int(80 * sfreq), int(81 * sfreq))
        data[:N_EEG, burst] += 40e-6 * rng.standard_normal((N_EEG, burst.stop - burst.start))
    # blinks on the EOG channel and, attenuated, on two frontal channels
    blink = np.zeros(n)
    for bt in BLINK_TIMES:
        blink += 300e-6 * np.exp(-0.5 * ((t - bt) / 0.08) ** 2)
    data[N_EEG] += blink
    data[0] += 0.5 * blink
    data[1] += 0.5 * blink
    raw = mne.io.RawArray(data, info, first_samp=first_samp, verbose=False)
    raw.set_montage(mont, on_missing='ignore')
    if meas_date:
        raw.set_meas_date(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
    t_off = raw.first_time if raw.annotations.orig_time is not None else 0.0
    stim = np.arange(5.0, 115.0, 2.5)
    raw.set_annotations(mne.Annotations(stim + t_off, 0, ['stim'] * len(stim),
                                        orig_time=raw.annotations.orig_time))
    raw.save(str(path), overwrite=True, verbose=False)
    return str(path)


def run_app(tmp_path, cfg):
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    proc = subprocess.run([sys.executable, os.path.join(APP_DIR, 'main.py')],
                          cwd=tmp_path, capture_output=True, text=True)
    product = json.loads((tmp_path / 'product.json').read_text())['brainlife']
    msgs = [(i['type'], i['msg']) for i in product if 'msg' in i]
    return proc, msgs


def output(tmp_path):
    raw = mne.io.read_raw_fif(str(tmp_path / 'out_dir' / 'raw.fif'), verbose=False)
    # stored onsets include first_time whether or not orig_time is set
    t_off = raw.first_time
    ann = [(float(o - t_off), float(d), str(s)) for o, d, s in
           zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)]
    return raw, ann


def hits(ann, label, t0, t1):
    return [a for a in ann if a[2] == label and a[0] < t1 and a[0] + a[1] > t0]


@pytest.fixture(scope='module')
def default_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('default')
    path = make_raw(tmp / 'in.fif')
    proc, msgs = run_app(tmp, {'raw': path})
    assert proc.returncode == 0, proc.stderr
    return tmp, msgs


def test_flat_channel_marked_bad(default_run):
    raw, ann = output(default_run[0])
    names = mne.channels.make_standard_montage('standard_1020').ch_names
    assert names[FLAT_CH] in raw.info['bads']
    # a bad channel does not annotate the whole recording
    assert not any(a[2] == 'BAD_flat' and a[1] > 10 for a in ann)


def test_brief_flat_annotated_not_bad(default_run):
    raw, ann = output(default_run[0])
    names = mne.channels.make_standard_montage('standard_1020').ch_names
    assert names[BRIEF_FLAT_CH] not in raw.info['bads']
    assert hits(ann, 'BAD_flat', 60.5, 62.5)


def test_step_annotated(default_run):
    raw, ann = output(default_run[0])
    names = mne.channels.make_standard_montage('standard_1020').ch_names
    assert names[STEP_CH] not in raw.info['bads']
    assert hits(ann, 'BAD_step', 39.8, 40.7)
    assert hits(ann, 'BAD_ptp', 39.8, 40.7)
    assert not hits(ann, 'BAD_step', 0, 35)


def test_muscle_annotated(default_run):
    _, ann = output(default_run[0])
    assert hits(ann, 'BAD_muscle', 80.0, 81.0)
    assert not hits(ann, 'BAD_muscle', 20.0, 35.0)


def test_blinks_are_events(default_run):
    _, ann = output(default_run[0])
    blinks = [a for a in ann if a[2] == 'blink']
    found = sum(any(abs(b[0] + b[1] / 2 - bt) < 0.15 for b in blinks) for bt in BLINK_TIMES)
    assert found >= 0.8 * len(BLINK_TIMES)
    assert not any(a[2].upper().startswith('BAD') and 'blink' in a[2] for a in ann)


def test_existing_annotations_kept_and_outputs(default_run):
    tmp, msgs = default_run
    _, ann = output(tmp)
    assert sum(a[2] == 'stim' for a in ann) == len(np.arange(5.0, 115.0, 2.5))
    assert (tmp / 'out_report' / 'report.html').exists()
    assert any(f.endswith('.png') for f in os.listdir(tmp / 'out_figs'))
    assert any(t == 'success' for t, _ in msgs)


def test_custom_labels_and_replace(tmp_path):
    path = make_raw(tmp_path / 'in.fif')
    proc, _ = run_app(tmp_path, {'raw': path, 'steps_label': 'BAD_jump', 'muscle_enabled': False,
                                 'blink_enabled': False})
    assert proc.returncode == 0, proc.stderr
    _, ann1 = output(tmp_path)
    assert hits(ann1, 'BAD_jump', 39.8, 40.7)
    first = tmp_path / 'first.fif'
    os.replace(tmp_path / 'out_dir' / 'raw.fif', first)

    # rerun on the output: replaced by default (same count) ...
    proc, _ = run_app(tmp_path, {'raw': str(first), 'steps_label': 'BAD_jump',
                                 'muscle_enabled': False, 'blink_enabled': False})
    assert proc.returncode == 0, proc.stderr
    _, ann2 = output(tmp_path)
    assert len(ann2) == len(ann1)
    # ... and stacked with replace_previous false
    proc, _ = run_app(tmp_path, {'raw': str(first), 'steps_label': 'BAD_jump',
                                 'muscle_enabled': False, 'blink_enabled': False,
                                 'replace_previous': False})
    assert proc.returncode == 0, proc.stderr
    _, ann3 = output(tmp_path)
    assert len(ann3) > len(ann1)


def test_low_sfreq_no_meas_date(tmp_path):
    path = make_raw(tmp_path / 'in.fif', sfreq=250.0, meas_date=False)
    proc, msgs = run_app(tmp_path, {'raw': path})
    assert proc.returncode == 0, proc.stderr
    assert any('muscle' in m and 'Nyquist' in m for t, m in msgs if t == 'warning')
    _, ann = output(tmp_path)
    assert hits(ann, 'BAD_step', 39.8, 40.7)


def test_eog_proxy_channel(tmp_path):
    path = make_raw(tmp_path / 'in.fif')
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False).drop_channels(['EOG1'])
    raw.save(path, overwrite=True, verbose=False)
    proc, _ = run_app(tmp_path, {'raw': path, 'eog_channels': 'Fp1', 'muscle_enabled': False})
    assert proc.returncode == 0, proc.stderr
    _, ann = output(tmp_path)
    assert len([a for a in ann if a[2] == 'blink']) >= 0.8 * len(BLINK_TIMES)


def test_exclude_channel(tmp_path):
    path = make_raw(tmp_path / 'in.fif')
    flat = mne.channels.make_standard_montage('standard_1020').ch_names[FLAT_CH]
    proc, msgs = run_app(tmp_path, {'raw': path, 'exclude': flat, 'muscle_enabled': False})
    assert proc.returncode == 0, proc.stderr
    raw, ann = output(tmp_path)
    assert flat not in raw.info['bads']
    assert hits(ann, 'BAD_step', 39.8, 40.7)
    assert any(flat in m for t, m in msgs if t == 'info')


@pytest.mark.parametrize('cfg, text', [
    ({'bad_percent': 150}, 'bad_percent'),
    ({'ptp_eeg': 'abc'}, 'ptp_eeg'),
    ({'muscle_filter_freq': '140,110'}, 'muscle_filter_freq'),
    ({'blink_label': 'BAD_flat'}, 'distinct'),
    ({'eog_channels': 'NOPE'}, 'NOPE'),
    ({'exclude': 'NOPE'}, 'NOPE'),
    ({'flat_enabled': 'maybe'}, 'flat_enabled'),
])
def test_invalid_parameters_fail_cleanly(tmp_path, cfg, text):
    path = make_raw(tmp_path / 'in.fif')
    proc, msgs = run_app(tmp_path, {'raw': path, **cfg})
    assert proc.returncode == 1
    assert 'Traceback' not in proc.stderr
    assert any(text in m for t, m in msgs if t == 'error')


def test_missing_raw_fails_cleanly(tmp_path):
    proc, msgs = run_app(tmp_path, {})
    assert proc.returncode == 1
    assert 'Traceback' not in proc.stderr


def _steps_raw(path):  # noqa: D401
    """Steps on 12 of 32 channels every 10 s, no muscle activity at all."""
    rng = np.random.default_rng(1)
    mont = mne.channels.make_standard_montage('standard_1020')
    info = mne.create_info(mont.ch_names[:N_EEG], 500.0, 'eeg')
    n = int(DURATION * 500)
    data = rng.standard_normal((N_EEG, n)) * 10e-6
    for t in np.arange(10.0, DURATION - 5, 10.0):
        chs = rng.choice(N_EEG, 12, replace=False)
        data[chs, int(t * 500):] += rng.choice([-1, 1], (12, 1)) * 2e-3
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(mont)
    raw.save(str(path), overwrite=True, verbose=False)
    return str(path)


@pytest.mark.parametrize('exclude', [True, False])
def test_muscle_ignores_steps(tmp_path, exclude):
    path = _steps_raw(tmp_path / 'in_raw.fif')
    proc, _ = run_app(tmp_path, {'raw': path, 'blink_enabled': False,
                                 'muscle_exclude_detected': exclude})
    assert proc.returncode == 0, proc.stderr
    _, ann = output(tmp_path)
    n_steps = len(np.arange(10.0, DURATION - 5, 10.0))
    assert len([a for a in ann if a[2] == 'BAD_step']) >= n_steps
    n_muscle = len([a for a in ann if a[2] == 'BAD_muscle'])
    if exclude:
        assert n_muscle == 0
    else:   # the behaviour the option corrects: steps read as muscle
        assert n_muscle > 0
