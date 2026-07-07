# BIDS workflow

`opm-source-toolbox` can read a [BIDS](https://bids.neuroimaging.io)-MEG dataset and write
atlas ROI source time series back out as a **BIDS-Derivatives** dataset. This is the
recommended way to run the toolbox across a multi-subject study.

## Expected input layout

```
bids_root/
  dataset_description.json
  sub-01/[ses-1/]meg/sub-01_..._meg.fif
  sub-02/[ses-1/]meg/sub-02_..._meg.fif
  derivatives/
    freesurfer/              # recon-all output, one folder per subject
      sub-01/                # (mri/, surf/, label/, bem/ ...)
      sub-02/
```

Two things live outside the raw `meg/` folder:

- **Anatomy**: FreeSurfer reconstructions are expected under
  `derivatives/freesurfer/sub-XX`. Override the location with `--subjects-dir`.
- **Coregistration** (head→MRI `trans`): resolved per recording, in order, from
  1. a `*_trans.fif` sidecar next to the MEG file, then
  2. the BIDS anatomical landmarks / `*_coordsystem.json`
     (via `mne_bids.get_head_mri_trans`; the computed transform is cached as a
     `*_trans.fif`). Choose the source with `--trans {auto,sidecar,landmarks}`.

## Fetch the atlas once

```bash
uv run opm-source-fetch-atlas --atlas-name schaefer
```

## Export ROI time series as BIDS derivatives

```bash
uv run opm-source-bids-export \
  --bids-root /data/study_bids \
  --deriv-name opm-source-roi
```

Filter the recordings with `--subjects`, `--sessions`, `--tasks`, `--runs`,
`--acquisitions` (comma-separated label lists, no `sub-`/`ses-` prefixes). Source-model
settings mirror the manifest exporter: `--atlas-parc`, `--inverse-kind {mne,lcmv}`,
`--mne-method`, `--source-spacing`, `--snr`, and so on.

## Output layout

```
bids_root/derivatives/opm-source-roi/
  dataset_description.json                      # DatasetType: derivative
  sub-01/[ses-1/]meg/
    sub-01_..._desc-<atlas>_timeseries.tsv      # rows = time, cols = ROIs
    sub-01_..._desc-<atlas>_timeseries.json     # SamplingFrequency, StartTime, Columns, provenance
```

The `_timeseries.tsv` has one row per time point and one column per ROI (header row =
ROI names). The JSON sidecar records the sampling frequency, start time, ROI column
names, atlas, and source/coregistration provenance.

## Python API

```python
from opm_source_toolbox import (
    SourceProjectionConfig,
    load_subject_specs_from_bids,
    export_bids_derivatives,
)

specs = load_subject_specs_from_bids("/data/study_bids", tasks=["rest"])
export_bids_derivatives(
    specs,
    deriv_root="/data/study_bids/derivatives/opm-source-roi",
    config=SourceProjectionConfig(atlas_parc="Schaefer2018_200Parcels_7Networks_order"),
    source_bids_root="/data/study_bids",
)
```

`load_subject_specs_from_bids` returns the same `SubjectProjectionSpec` objects used by
the manifest/FIF workflows, so the source-projection behaviour is identical — only the
input discovery and output layout are BIDS-aware.
