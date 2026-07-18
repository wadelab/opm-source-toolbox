# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
[Semantic Versioning](https://semver.org/).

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
