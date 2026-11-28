# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- **CSV reader scrambled matrices longer than 1,000 samples.** `load_matrix_csv` sorted
  the `t000`, `t001`, ... columns as text, so `t1000` landed between `t100` and `t101`.
  Numbered columns are now ordered by their number; other column names keep file order,
  and the name column is never read as data.
- **BIDS export with `noise_cov_kind="offtag"` raised** "Off-tag noise covariance was not
  precomputed". Both exporters now run through one projection loop,
  `sensor_to_roi.iter_subject_projections`, so their set-up cannot drift apart again.
- **Provenance recorded the requested conductor, not the one used.** `metadata.json` now
  records `conductor_kind_used` and `bem_solution` per item and `conductor_kinds_used`
  per subject, plus a `settings` block holding every projection setting (including
  `snr`, `lambda2`, `loose`, `depth`) and the toolbox and MNE versions. BIDS sidecars
  carry the same `SourceProjectionSettings`, and their `Sources` block now also lists the
  conductor and BEM used, channel counts, dropped and bad channels.
- **The forward model could use a different FIF from the one recorded.** A same-named,
  co-registered FIF in `subject_dir` replaced the item's file for the forward model only.
  It is now resolved once and used for the covariances, the inside-skull check, the
  alignment-QC images and the metadata as well.
- **The BIDS reader ignored `channels.tsv`.** Channels marked `bad` there are now left
  out. `SensorMatrixSpec` gains `bad_channels`, also settable in manifests (item or
  subject level).
- **BIDS output names dropped the `proc-` entity**, so recordings differing only in it
  overwrote each other. Names now keep it; later parts of split recordings (read whole
  from the first part) are skipped; and an export refuses, before writing anything, to
  send two recordings to one file.
- **`opm-source-fetch-atlas` left an atlas that could not be loaded** on a machine
  without FreeSurfer: it copied annotation files only. `fetch_atlas` now also makes sure
  the atlas subject has its surfaces, downloading fsaverage's when no copy is found
  (`--no-fetch-surfaces` / `fetch_surfaces=False` to skip). The lower-level
  `fetch_schaefer_annotations` and `import_annotation_pair` still copy annotations only.

### Changed
- An export of a subject with no sensor items now raises instead of writing an empty
  metadata file.

## [0.3.0] - 2026-07-18

### Added
- **Off-tag FFT noise covariance** for frequency-tagging designs.
  - `opm_source_toolbox.core.build_offtag_fft_noise_covariance(...)` estimates a sensor
    noise covariance from the off-tag rFFT bins of coherent averages: it keeps the real
    and imaginary coefficients in `[fmin, fmax]` Hz, excludes the tag band
    `[exclude_fmin, exclude_fmax]`, and accumulates their (uncentred) second-moment
    covariance. Defaults keep 15–35 Hz excluding 22–27 Hz.
  - Feeding this data-driven estimate to `make_inverse_operator` gives dSPM/sLORETA the
    noise normalisation they need. With an identity/ad-hoc covariance, dSPM localises to
    the leadfield's own structure rather than to the signal.
  - Wired into the generic sensor-to-ROI backend: `SourceProjectionConfig` gains
    `noise_cov_kind="offtag"` plus `offtag_fmin` / `offtag_fmax` /
    `offtag_exclude_fmin` / `offtag_exclude_fmax`. The covariance is pooled once per
    subject across all items, then restricted per item to the channels that survive
    geometry checks.
  - `opm-source-export-rois` gains `--noise-cov-kind {none,offtag}` and
    `--offtag-band-hz FMIN FMAX EXCL_FMIN EXCL_FMAX`.
  - Export metadata records `noise_cov_kind` and `offtag_band_hz`.
  - Supported for `inverse_kind="mne"`. Items must share channel ordering, sampling
    rate, and length so their rFFT bins align.

## [0.2.0] - 2025

### Added
- **BIDS support.** Read BIDS-MEG datasets and write ROI time series as a valid
  BIDS-Derivatives dataset.
  - `opm_source_toolbox.bids_io.load_subject_specs_from_bids(...)` enumerates recordings
    via `mne-bids`, resolves FreeSurfer anatomy (default
    `derivatives/freesurfer/sub-XX`) and head→MRI coregistration (`*_trans.fif` sidecar
    or BIDS anatomical landmarks), and builds the existing `SubjectProjectionSpec`
    objects.
  - `opm_source_toolbox.bids_derivatives.export_bids_derivatives(...)` writes
    `dataset_description.json` plus per-recording `_desc-<atlas>_timeseries.tsv`/`.json`.
  - New console script `opm-source-bids-export`.
  - New docs: `docs/bids_workflow.md`.

### Changed
- **Relicensed to MIT.**
- Core install is now headless: `mne-bids` added to core dependencies; the GUI/vis stack
  (`pyvista`, `pyvistaqt`, `pyqt5`) moved to the `alignment-qc` extra.
- Removed the unused `scikit-learn` dependency.
- Fixed a stale surface-render test (six views, not four).

## [0.1.0]

### Added
- Initial standalone `opm-source-roi` package: manifest/FIF driven sensor-to-ROI export,
  atlas fetch, surface rendering, and alignment QC, with console scripts
  `opm-source-fetch-atlas`, `opm-source-manifest-export`, `opm-source-alignment-qc`, and
  `opm-source-surface-vector`.
