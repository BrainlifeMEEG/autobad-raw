<h1 align="center">Automatic Bad Channel and Artifact Detection for MEG/EEG Raw Data</h1>

<p align="center">
  Detects bad channels and annotates artifacts (flat signal, large amplitude, jumps, muscle, blinks, heartbeats) in continuous MEG/EEG data with MNE-Python, and outputs the annotated raw .fif.
</p>

<p align="center">
  <a href="https://github.com/brainlife/abcd-spec"><img src="https://img.shields.io/badge/ABCD_Spec-v1.1-green.svg" alt="ABCD Spec v1.1"></a>
  <a href="https://brainlife.io/app/6b21b0aa42aac8c923cdb5f5"><img src="https://img.shields.io/badge/Brainlife-app-blue.svg" alt="Run on brainlife.io"></a>
  <a href="license.txt"><img src="https://img.shields.io/badge/License-AGPL--3.0-lightgrey.svg" alt="License"></a>
</p>

## At a glance

<!-- brainlife-app:begin (generated from the App manifest; edit the manifest, not this block) -->

> **Detects bad channels and annotates artifacts (flat signal, large amplitude, jumps, muscle, blinks, heartbeats) in continuous MEG/EEG data with MNE-Python, and outputs the annotated raw .fif.**

Runs a set of artifact detectors on continuous data. On a band-passed copy, `flat` and `ptp` measure peak-to-peak amplitude in sliding windows, and `steps` finds sample-to-sample jumps far above each channel's median. A brief event does not condemn a channel: a channel is marked bad only when it is flagged for at least `bad_percent` % of the recording; otherwise its flagged segments are annotated, one annotation for all channels. Bad channels, including those already bad in the input, do not produce annotations. `muscle` follows `mne.preprocessing.annotate_muscle_zscore` on the unfiltered data, `lof` uses `mne.preprocessing.find_bad_channels_lof`, and blinks and heartbeats come from `find_eog_events` / `find_ecg_events`. Every annotation label can be set; by default, artifacts are labelled `BAD_<detector>`, which MNE rejects by default (`reject_by_annotation`), while blinks and heartbeats are labelled `blink` and `cardiac`, which it does not. Use it before epoching, so that epochs overlapping artifacts can be dropped (by `mne.Epochs`, or later by annotation). It needs a continuous raw `.fif` recording and saves the data unfiltered, with the bad channels in `info['bads']` and the annotations added, plus a report with one section per detector.

| | |
|---|---|
| **Inputs** | `neuro/meeg/mne/raw` |
| **Outputs** | `neuro/meeg/mne/raw` · `report/html` |
| **Container** | `brainlifemeeg/mne:1.12.1` |
| **Resources** | 4 CPUs · 40 GB memory · 4 h walltime |
| **Run it** | [brainlife.io/app/6b21b0aa42aac8c923cdb5f5](https://brainlife.io/app/6b21b0aa42aac8c923cdb5f5) |

#### Inputs

| Input | Datatype | Required | Description |
|---|---|---|---|
| `raw` | `neuro/meeg/mne/raw` | yes | Continuous raw MEG/EEG data, ideally unfiltered (the muscle detector looks above 100 Hz). |

#### Outputs

| Output | Datatype | Description |
|---|---|---|
| `out_dir` | `neuro/meeg/mne/raw` (tag `autobad`) | The input data with bad channels marked and artifact annotations added (`raw.fif`). |
| `out_figs` | — | Per-detector figures (PNG): % of time flagged per channel, signal excerpts of the most flagged channels and their neighbours, muscle scores, blink image and topographies, annotation timeline; not archived, shown in `product.json`. |
| `out_report` | `report/html` | HTML QC report (`report.html`) with a summary, the bad channels and their reason, and one section per detector. |

<details>
<summary><b>Parameters</b> (37)</summary>

| Parameter | Type | Default | Description |
|---|---|---|---|
| `picks` | string | `data` | Channels to analyse: `data` (all MEG and EEG channels), or a comma-separated list of channel types (`mag`, `grad`, `eeg`) and/or channel names. |
| `exclude` | string | `""` | Comma-separated channels left out of every detector (e.g. a reference channel that is flat by design); they are kept unchanged in the output and never marked bad. Names must exist in the data. |
| `filter` | string | `1,100` | Band-pass `low,high` (Hz) of the copy used by `flat`, `ptp`, `steps` and `lof`, and for the figures. The output data are not filtered. The upper edge is lowered below Nyquist if needed. |
| `window` | number | `1.0` | Length (s) of the sliding windows, with half overlap, in which `flat` and `ptp` measure peak-to-peak amplitude. |
| `min_duration` | number | `0.05` | Segments shorter than this (s) are not annotated by `flat`, `ptp` and `steps`. |
| `bad_percent` | number | `30` | A channel flagged by `flat`, `ptp` or `steps` for at least this percentage of the recording is marked bad; below it, its flagged segments are annotated instead. |
| `replace_previous` | boolean | `true` | If `true`, annotations already in the input whose label is one of the labels below are removed first, so rerunning the App replaces them. If `false`, they are kept and the new ones are added. |
| `flat_enabled` | boolean | `true` | Run the `flat` detector: peak-to-peak below threshold in a window. |
| `flat_label` | string | `BAD_flat` | Annotation label of `flat` segments. |
| `flat_eeg` | number | `1e-06` | `flat` threshold for EEG (V). |
| `flat_mag` | number | `1e-15` | `flat` threshold for magnetometers (T). |
| `flat_grad` | number | `1e-14` | `flat` threshold for gradiometers (T/m). |
| `ptp_enabled` | boolean | `true` | Run the `ptp` detector: peak-to-peak above threshold in a window (pop-offs, large drifts). |
| `ptp_label` | string | `BAD_ptp` | Annotation label of `ptp` segments. |
| `ptp_eeg` | number | `0.0005` | `ptp` threshold for EEG (V). The default, 500 µV, is above typical blink amplitude. |
| `ptp_mag` | number | `5e-12` | `ptp` threshold for magnetometers (T). |
| `ptp_grad` | number | `5e-10` | `ptp` threshold for gradiometers (T/m). |
| `steps_enabled` | boolean | `true` | Run the `steps` detector: a sample-to-sample jump larger than `steps_factor` times the channel's median jump. |
| `steps_label` | string | `BAD_step` | Annotation label of `steps` segments. |
| `steps_factor` | number | `50` | Ratio to the channel's median absolute sample-to-sample difference above which a jump is flagged. |
| `steps_pad` | number | `0.1` | Time (s) flagged on each side of a jump. |
| `muscle_enabled` | boolean | `true` | Run the `muscle` detector: z-scored high-frequency envelope averaged across channels of the first data type present (mag, grad, then eeg), on the unfiltered data, as in `mne.preprocessing.annotate_muscle_zscore`. |
| `muscle_label` | string | `BAD_muscle` | Annotation label of `muscle` segments. |
| `muscle_threshold` | number | `5` | z-score above which data are annotated as muscle. |
| `muscle_filter_freq` | string | `110,140` | Band `low,high` (Hz) of the muscle envelope. If it reaches 90 % of Nyquist, the App uses the highest 30 Hz band below that (warning), or skips the detector if that band would start below 60 Hz. |
| `muscle_min_length_good` | number | `0.2` | Artifact-free gaps shorter than this (s) between muscle segments are merged into them. |
| `muscle_exclude_detected` | boolean | `true` | Leave the segments labelled by `flat`, `ptp` and `steps` (plus 0.2 s on each side) out of the muscle z-score. A jump or a large deflection has energy in the muscle band and would otherwise be labelled muscle as well, and its outliers would inflate the z-score. Set `false` to score muscle on the whole recording. |
| `lof_enabled` | boolean | `false` | Run the `lof` detector: `mne.preprocessing.find_bad_channels_lof` per channel type, on data outside the segments annotated with a label starting with `BAD`. Marks channels bad, never annotates. |
| `lof_threshold` | number | `1.5` | LOF score above which a channel is marked bad. |
| `lof_n_neighbors` | integer | `20` | Number of neighbours for LOF; the detector is skipped for a channel type with that many good channels or fewer. |
| `blink_enabled` | boolean | `true` | Annotate blinks found by `mne.preprocessing.find_eog_events`. Skipped (with a message) when there is no EOG channel and `eog_channels` is empty. |
| `blink_label` | string | `blink` | Annotation label of blinks. The default does not start with `BAD`, so MNE does not reject these segments by default. |
| `eog_channels` | string | `""` | Comma-separated channels to detect blinks on, e.g. EEG channels near the eyes when there is no EOG channel. Empty: the EOG channels of the data. |
| `blink_duration` | number | `0.5` | Length (s) of each blink annotation, centred on the blink peak. |
| `cardiac_enabled` | boolean | `false` | Annotate heartbeats found by `mne.preprocessing.find_ecg_events` (zero-length annotations). |
| `cardiac_label` | string | `cardiac` | Annotation label of heartbeats. |
| `ecg_channels` | string | `""` | Channel to detect heartbeats on (the first one listed is used). Empty: the ECG channels of the data; the detector is skipped (with a message) when there is none. |

</details>

<!-- brainlife-app:end -->

## Running the App

### On brainlife.io

1. Open the App at [brainlife.io/app/6b21b0aa42aac8c923cdb5f5](https://brainlife.io/app/6b21b0aa42aac8c923cdb5f5).
2. Select the input `raw`: a `neuro/meeg/mne/raw` dataset from your project.
3. Optionally adjust the detectors and their thresholds; set `eog_channels` if the data have no EOG channel.
4. Press **Execute**.
5. The annotated raw data (`raw.fif`) and the report are saved to your project; the process page shows the per-detector summary and figures (from `product.json`).

### Locally

You need Singularity/Apptainer, which pulls the image `brainlifemeeg/mne:1.12.1` named in `main`.

1. Clone the App with its `brainlife_utils` submodule:

   ```bash
   git clone --recurse-submodules --branch v1.0 https://github.com/BrainlifeMEEG/autobad-raw.git
   cd autobad-raw
   ```

2. Create a `config.json` with the input path and any parameters to change:

   ```bash
   cat > config.json <<'EOF'
   {
       "raw": "/path/to/sub-01_task-example_raw.fif",
       "ptp_eeg": 0.0005,
       "eog_channels": ""
   }
   EOF
   ```

3. Run the App:

   ```bash
   ./main
   ```

   The annotated data is written to `out_dir/`, the figures to `out_figs/` and the report to `out_report/`; `product.json` is written to the current directory.

## Configuration Parameters

The input path is the config key `raw`; the other keys are the parameters below. A key that is absent or blank takes its default. Amplitudes are in SI units (V, T, T/m). Every parameter is checked before use; an invalid value (or an `exclude`, `eog_channels` or `ecg_channels` name missing from the data) stops the App with an error in `product.json` and on stderr.

| key | type | default | description |
|---|---|---|---|
| `picks` | string | `data` | Channels to analyse: `data` (all MEG and EEG channels), or a comma-separated list of channel types (`mag`, `grad`, `eeg`) and/or channel names. |
| `exclude` | string | `""` | Comma-separated channels left out of every detector (e.g. a reference channel that is flat by design); they are kept unchanged in the output and never marked bad. Names must exist in the data. |
| `filter` | string | `1,100` | Band-pass `low,high` (Hz) of the copy used by `flat`, `ptp`, `steps` and `lof`, and for the figures. The output data are not filtered. The upper edge is lowered below Nyquist if needed. |
| `window` | number | `1.0` | Length (s) of the sliding windows, with half overlap, in which `flat` and `ptp` measure peak-to-peak amplitude. |
| `min_duration` | number | `0.05` | Segments shorter than this (s) are not annotated by `flat`, `ptp` and `steps`. |
| `bad_percent` | number | `30` | A channel flagged by `flat`, `ptp` or `steps` for at least this percentage of the recording is marked bad; below it, its flagged segments are annotated instead. |
| `replace_previous` | boolean | `true` | If `true`, annotations already in the input whose label is one of the labels below are removed first, so rerunning the App replaces them. If `false`, they are kept and the new ones are added. |
| `flat_enabled` | boolean | `true` | Run the `flat` detector: peak-to-peak below threshold in a window. |
| `flat_label` | string | `BAD_flat` | Annotation label of `flat` segments. |
| `flat_eeg` | number | `1e-06` | `flat` threshold for EEG (V). |
| `flat_mag` | number | `1e-15` | `flat` threshold for magnetometers (T). |
| `flat_grad` | number | `1e-14` | `flat` threshold for gradiometers (T/m). |
| `ptp_enabled` | boolean | `true` | Run the `ptp` detector: peak-to-peak above threshold in a window (pop-offs, large drifts). |
| `ptp_label` | string | `BAD_ptp` | Annotation label of `ptp` segments. |
| `ptp_eeg` | number | `0.0005` | `ptp` threshold for EEG (V). The default, 500 µV, is above typical blink amplitude. |
| `ptp_mag` | number | `5e-12` | `ptp` threshold for magnetometers (T). |
| `ptp_grad` | number | `5e-10` | `ptp` threshold for gradiometers (T/m). |
| `steps_enabled` | boolean | `true` | Run the `steps` detector: a sample-to-sample jump larger than `steps_factor` times the channel's median jump. |
| `steps_label` | string | `BAD_step` | Annotation label of `steps` segments. |
| `steps_factor` | number | `50` | Ratio to the channel's median absolute sample-to-sample difference above which a jump is flagged. |
| `steps_pad` | number | `0.1` | Time (s) flagged on each side of a jump. |
| `muscle_enabled` | boolean | `true` | Run the `muscle` detector: z-scored high-frequency envelope averaged across channels of the first data type present (mag, grad, then eeg), on the unfiltered data, as in `mne.preprocessing.annotate_muscle_zscore`. |
| `muscle_label` | string | `BAD_muscle` | Annotation label of `muscle` segments. |
| `muscle_threshold` | number | `5` | z-score above which data are annotated as muscle. |
| `muscle_filter_freq` | string | `110,140` | Band `low,high` (Hz) of the muscle envelope. If it reaches 90 % of Nyquist, the App uses the highest 30 Hz band below that (warning), or skips the detector if that band would start below 60 Hz. |
| `muscle_min_length_good` | number | `0.2` | Artifact-free gaps shorter than this (s) between muscle segments are merged into them. |
| `muscle_exclude_detected` | boolean | `true` | Leave the segments labelled by `flat`, `ptp` and `steps` (plus 0.2 s on each side) out of the muscle z-score. A jump or a large deflection has energy in the muscle band and would otherwise be labelled muscle as well, and its outliers would inflate the z-score. Set `false` to score muscle on the whole recording. |
| `lof_enabled` | boolean | `false` | Run the `lof` detector: `mne.preprocessing.find_bad_channels_lof` per channel type, on data outside the segments annotated with a label starting with `BAD`. Marks channels bad, never annotates. |
| `lof_threshold` | number | `1.5` | LOF score above which a channel is marked bad. |
| `lof_n_neighbors` | integer | `20` | Number of neighbours for LOF; the detector is skipped for a channel type with that many good channels or fewer. |
| `blink_enabled` | boolean | `true` | Annotate blinks found by `mne.preprocessing.find_eog_events`. Skipped (with a message) when there is no EOG channel and `eog_channels` is empty. |
| `blink_label` | string | `blink` | Annotation label of blinks. The default does not start with `BAD`, so MNE does not reject these segments by default. |
| `eog_channels` | string | `""` | Comma-separated channels to detect blinks on, e.g. EEG channels near the eyes when there is no EOG channel. Empty: the EOG channels of the data. |
| `blink_duration` | number | `0.5` | Length (s) of each blink annotation, centred on the blink peak. |
| `cardiac_enabled` | boolean | `false` | Annotate heartbeats found by `mne.preprocessing.find_ecg_events` (zero-length annotations). |
| `cardiac_label` | string | `cardiac` | Annotation label of heartbeats. |
| `ecg_channels` | string | `""` | Channel to detect heartbeats on (the first one listed is used). Empty: the ECG channels of the data; the detector is skipped (with a message) when there is none. |

## Local Testing

The tests build synthetic recordings (32 EEG channels and an EOG channel with a flat channel, a brief flat stretch, a pop-off, a muscle burst and blinks) and run the App on them:

```bash
python3 -m pytest tests
```

## Technical Details

- Detection order: `flat`, `ptp` and `steps` are computed for every channel first; the channels they mark bad (and those already bad in the input) then do not annotate and are left out of `muscle` and `lof`. With `muscle_exclude_detected` (default), `muscle` also ignores the segments labelled by `flat`, `ptp` and `steps`, so it reports only muscle activity not already covered by them. `lof` runs after `muscle` and ignores every segment whose label starts with `BAD`.
- Data are processed in chunks of 32 channels so that memory stays at about twice the size of the recording.
- Annotations are global (not tied to channels). The report names, for each detector, which channels were flagged.
- Blinks and heartbeats never mark channels bad. A blink rate below 1/min or above 60/min is reported as a warning, as it usually means the detection channel is not right.

## Limitations

- Thresholds depend on the system, units and preprocessing; check the report and adjust them before running on many recordings.
- `muscle` needs a sampling rate well above 2 × `muscle_filter_freq`; at low rates it moves the band down or is skipped.
- `steps` uses a ratio to the median jump, so a channel that is noisy throughout is less sensitive to jumps.

## Pipeline Position

After import/concatenation and before any filtering or epoching. The output keeps all channels: interpolate the bad channels next if needed, then filter and epoch. Epochs overlapping `BAD_*` segments are dropped by `mne.Epochs` by default, or can be kept at epoching and dropped later by annotation.

## Citing

If you use this App, please cite it, the software it builds on and brainlife.io:

- Automatic Bad Channel and Artifact Detection for MEG/EEG Raw Data. brainlife.io App. [brainlife.io/app/6b21b0aa42aac8c923cdb5f5](https://brainlife.io/app/6b21b0aa42aac8c923cdb5f5)
- Gramfort A, et al. MEG and EEG data analysis with MNE-Python. Front Neurosci 7(267):1-13 (2013). [doi:10.3389/fnins.2013.00267](https://doi.org/10.3389/fnins.2013.00267)
- Hayashi S, Caron BA, Heinsfeld AS, et al. brainlife.io: a decentralized and open-source cloud platform to support neuroscience research. *Nature Methods* 21:809–813 (2024). [doi:10.1038/s41592-024-02237-2](https://doi.org/10.1038/s41592-024-02237-2)
- Avesani P, McPherson B, Hayashi S, et al. The open diffusion data derivatives, brain data upcycling via integrated publishing of derivatives and reproducible open cloud services. *Scientific Data* 6:69 (2019). [doi:10.1038/s41597-019-0073-y](https://doi.org/10.1038/s41597-019-0073-y)

## Authors

- Maximilien Chaumon (https://github.com/dnacombo)

## Funding

[![Wellcome-226486/Z/22/Z](https://img.shields.io/badge/Wellcome-226486%2FZ%2F22%2FZ-purple.svg)](https://wellcome.org/)
[![NIH-NINDS-U24NS140384](https://img.shields.io/badge/NIH_NINDS-U24NS140384-green.svg)](https://reporter.nih.gov/project-details/11261037)
[![NIH-NINDS-UM1NS132207](https://img.shields.io/badge/NIH_NINDS-UM1NS132207-green.svg)](https://reporter.nih.gov/project-details/11411328)
[![NIH-NIBIB-R01EB029272](https://img.shields.io/badge/NIH_NIBIB-R01EB029272-green.svg)](https://reporter.nih.gov/project-details/10262925)
[![NIH-NIBIB-R01EB030896](https://img.shields.io/badge/NIH_NIBIB-R01EB030896-green.svg)](https://reporter.nih.gov/project-details/10428625)
[![NIH-NIMH-R01MH126699](https://img.shields.io/badge/NIH_NIMH-R01MH126699-green.svg)](https://reporter.nih.gov/project-details/10460628)
[![NIH-NIDCD-R01DC020088](https://img.shields.io/badge/NIH_NIDCD-R01DC020088-green.svg)](https://reporter.nih.gov/project-details/11140284)
[![NSF-BCS-1734853](https://img.shields.io/badge/NSF_BCS-1734853-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1734853)
[![NSF-BCS-2203524](https://img.shields.io/badge/NSF_BCS-2203524-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2203524)
[![NSF-IIS-1636893](https://img.shields.io/badge/NSF_IIS-1636893-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1636893)
[![NSF-OAC-2148729](https://img.shields.io/badge/NSF_OAC-2148729-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2148729)
[![NSF-IIS-1912270](https://img.shields.io/badge/NSF_IIS-1912270-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1912270)
[![NSF-IIS-2148700](https://img.shields.io/badge/NSF_IIS-2148700-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2148700)
[![NSF-OAC-1916518](https://img.shields.io/badge/NSF_OAC-1916518-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1916518)
[![ANR-20-NEUC-0004](https://img.shields.io/badge/ANR-20--NEUC--0004-orange.svg)](https://anr.fr/Project-ANR-20-NEUC-0004/)

<sub>brainlife.io, which runs this App, is publicly funded by Wellcome, the U.S. National Institutes of Health and the U.S. National Science Foundation; acknowledging that support helps keep it running. These Apps were also supported by the French Agence Nationale de la Recherche (ANR-20-NEUC-0004).</sub>

## License

Copyright (c) 2026 MEEG Brainlife team. Licensed under AGPL-3.0, see [license.txt](license.txt).
