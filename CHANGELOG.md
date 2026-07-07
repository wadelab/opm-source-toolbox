# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
[Semantic Versioning](https://semver.org/).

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
