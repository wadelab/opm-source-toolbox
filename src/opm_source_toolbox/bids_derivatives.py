"""Write ROI time series as a BIDS-Derivatives dataset.

Given projection specs (typically from :func:`opm_source_toolbox.bids_io.
load_subject_specs_from_bids`), this projects each recording to atlas ROIs and writes a
valid BIDS-Derivatives tree::

    <deriv_root>/dataset_description.json
    <deriv_root>/sub-XX/[ses-YY/]meg/sub-XX_..._desc-<parc>_timeseries.tsv
    <deriv_root>/sub-XX/[ses-YY/]meg/sub-XX_..._desc-<parc>_timeseries.json

The ``_timeseries`` TSV has one row per time point and one column per ROI (header row =
ROI names); the JSON sidecar records ``SamplingFrequency``, ``StartTime``, the ROI
``Columns``, and atlas/inverse provenance. No finalized BIDS spec for source-space
derivatives exists yet, so this follows the BIDS-Derivatives common conventions
(``desc-`` entity + ``_timeseries`` suffix).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, Sequence

import numpy as np

from . import __version__
from .core import ensure_dir
from .sensor_to_roi import (
    SourceProjectionConfig,
    SubjectProjectionSpec,
    iter_subject_projections,
    projection_settings,
)

BIDS_VERSION = "1.9.0"
DEFAULT_PIPELINE_NAME = "opm-source-roi"
_CODE_URL = "https://github.com/wadelab/opm-source-toolbox"


def _bids_label(value: str) -> str:
    """Reduce an arbitrary string to a BIDS-safe alphanumeric label."""
    return re.sub(r"[^A-Za-z0-9]", "", str(value)) or "roi"


def ensure_dataset_description(
    deriv_root: str,
    *,
    pipeline_name: str = DEFAULT_PIPELINE_NAME,
    pipeline_version: Optional[str] = None,
    source_bids_root: Optional[str] = None,
) -> str:
    """Create ``<deriv_root>/dataset_description.json`` for a derivative dataset."""
    ensure_dir(deriv_root)
    version = pipeline_version or __version__
    payload: dict[str, Any] = {
        "Name": pipeline_name,
        "BIDSVersion": BIDS_VERSION,
        "DatasetType": "derivative",
        "GeneratedBy": [
            {"Name": pipeline_name, "Version": version, "CodeURL": _CODE_URL}
        ],
    }
    if source_bids_root:
        payload["SourceDatasets"] = [{"URI": "file://" + os.path.abspath(source_bids_root)}]
    path = os.path.join(deriv_root, "dataset_description.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return path


def _entities_from_spec(spec) -> dict[str, Optional[str]]:
    ent = dict(spec.metadata.get("bids_entities") or {})
    # Fall back to a subject label so non-BIDS inputs still produce a usable name.
    if not ent.get("subject"):
        ent["subject"] = _bids_label(spec.name)
    return ent


# Entities a raw BIDS-MEG filename can carry, in BIDS order. ``split`` is left out on
# purpose: split files are one recording, read whole from the first part, so the
# derivative covers the whole recording.
_STEM_ENTITIES = (
    ("session", "ses"),
    ("task", "task"),
    ("acquisition", "acq"),
    ("run", "run"),
    ("processing", "proc"),
)


def _bids_stem(entities: dict[str, Optional[str]], desc: str) -> str:
    parts = [f"sub-{entities['subject']}"]
    for key, prefix in _STEM_ENTITIES:
        val = entities.get(key)
        if val not in (None, ""):
            parts.append(f"{prefix}-{val}")
    parts.append(f"desc-{desc}")
    parts.append("timeseries")
    return "_".join(parts)


def _relative_meg_dir(entities: dict[str, Optional[str]]) -> str:
    sub = f"sub-{entities['subject']}"
    ses = entities.get("session")
    datatype = entities.get("datatype") or "meg"
    if ses not in (None, ""):
        return os.path.join(sub, f"ses-{ses}", datatype)
    return os.path.join(sub, datatype)


def timeseries_tsv_path(deriv_root: str, entities: dict[str, Optional[str]], parc: str) -> str:
    """Return where :func:`write_roi_timeseries` writes the TSV for these entities."""
    stem = _bids_stem(entities, _bids_label(parc))
    return os.path.join(deriv_root, _relative_meg_dir(entities), f"{stem}.tsv")


def write_roi_timeseries(
    result,
    *,
    deriv_root: str,
    entities: dict[str, Optional[str]],
    parc: str,
    sfreq_hz: Optional[float],
    start_time_s: Optional[float],
    provenance: Optional[dict[str, Any]] = None,
    settings: Optional[dict[str, Any]] = None,
) -> str:
    """Write one ROI time-series result as a BIDS ``_timeseries`` TSV + JSON sidecar.

    ``provenance`` (files and per-recording facts) is written under ``Sources``;
    ``settings`` (every projection setting) under ``SourceProjectionSettings``.
    """
    tsv_path = timeseries_tsv_path(deriv_root, entities, parc)
    json_path = tsv_path[: -len(".tsv")] + ".json"
    ensure_dir(os.path.dirname(tsv_path))

    # BIDS timeseries: rows = time points, columns = ROIs.
    data = np.asarray(result.data, dtype=float).T  # (n_times, n_rois)
    header = "\t".join(result.roi_names)
    np.savetxt(tsv_path, data, delimiter="\t", header=header, comments="", fmt="%.9g")

    sidecar: dict[str, Any] = {
        "Description": "Atlas ROI source time series projected from OPM/MEG sensor data.",
        "SamplingFrequency": float(sfreq_hz) if sfreq_hz else None,
        "StartTime": float(start_time_s) if start_time_s is not None else 0.0,
        "Columns": list(result.roi_names),
        "Atlas": parc,
        "GeneratedBy": [{"Name": DEFAULT_PIPELINE_NAME, "Version": __version__, "CodeURL": _CODE_URL}],
    }
    if provenance:
        sidecar["Sources"] = provenance
    if settings:
        sidecar["SourceProjectionSettings"] = settings
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in sidecar.items() if v is not None}, f, indent=2)
        f.write("\n")
    return tsv_path


def export_bids_derivatives(
    subject_specs: Sequence[SubjectProjectionSpec],
    deriv_root: str,
    config: SourceProjectionConfig,
    *,
    pipeline_name: str = DEFAULT_PIPELINE_NAME,
    pipeline_version: Optional[str] = None,
    source_bids_root: Optional[str] = None,
) -> str:
    """Project every recording in ``subject_specs`` and write a BIDS-Derivatives tree.

    Runs the same projection loop as :func:`export_subject_sensor_matrices`
    (:func:`iter_subject_projections`); only the output layout differs.
    """
    config.validate()
    deriv_root = os.path.abspath(deriv_root)

    # Two recordings must never map to one output file: the second would silently
    # overwrite the first. Check every target name before any projection starts.
    targets: dict[str, str] = {}
    for subject_spec in subject_specs:
        for spec in subject_spec.items:
            path = timeseries_tsv_path(deriv_root, _entities_from_spec(spec), config.atlas_parc)
            if path in targets:
                raise ValueError(
                    f"Recordings {targets[path]!r} and {spec.name!r} would both be written to "
                    f"{path}; give them distinct BIDS entities or export them separately."
                )
            targets[path] = spec.name

    ensure_dataset_description(
        deriv_root,
        pipeline_name=pipeline_name,
        pipeline_version=pipeline_version,
        source_bids_root=source_bids_root,
    )
    settings = projection_settings(config)

    for subject_spec in subject_specs:
        for loaded_item, result in iter_subject_projections(subject_spec, config):
            write_roi_timeseries(
                result,
                deriv_root=deriv_root,
                entities=_entities_from_spec(loaded_item.spec),
                parc=config.atlas_parc,
                sfreq_hz=loaded_item.sfreq_hz,
                start_time_s=loaded_item.time_start_s,
                provenance={
                    "SourceFile": os.path.abspath(result.source_file),
                    "GeometryInfoFile": os.path.abspath(result.geometry_info_file),
                    "Trans": os.path.abspath(result.trans_path),
                    "InverseKind": config.inverse_kind,
                    "LabelMode": config.label_mode,
                    "ConductorKindUsed": result.conductor_kind,
                    "BemSolution": result.bem_solution,
                    "NumInputChannels": int(result.n_input_channels),
                    "NumUsedChannels": int(result.n_used_channels),
                    "DroppedSensorChannels": list(result.dropped_sensor_channels),
                    "BadChannels": list(loaded_item.spec.bad_channels),
                },
                settings=settings,
            )

    return deriv_root
