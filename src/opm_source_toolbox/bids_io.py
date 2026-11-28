"""Read a BIDS-MEG dataset and turn it into projection specs for the ROI exporter.

This is the BIDS-aware front door for the generic sensor-to-ROI workflow. It enumerates
MEG recordings with ``mne-bids``, resolves each subject's FreeSurfer anatomy and
head->MRI coregistration, and builds the same :class:`SubjectProjectionSpec` /
:class:`SensorMatrixSpec` objects used by the manifest/FIF paths. The heavy source
projection itself is entirely reused from :mod:`opm_source_toolbox.sensor_to_roi`.

Anatomy convention (BIDS Derivatives): FreeSurfer reconstructions live under
``<bids_root>/derivatives/freesurfer/sub-XX``. Override with ``subjects_dir`` if your
recon-all outputs live elsewhere.

Coregistration: for each recording the ``head -> MRI`` transform is resolved, in order,
from (1) an explicit ``*_trans.fif`` sidecar next to the MEG file, then (2) the BIDS
anatomical landmarks / ``*_coordsystem.json`` via :func:`mne_bids.get_head_mri_trans`
(the computed transform is cached as a ``*_trans.fif`` under ``trans_cache_dir``).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .sensor_to_roi import SensorMatrixSpec, SubjectProjectionSpec

# mne / mne-bids are imported lazily inside functions so that ``import
# opm_source_toolbox`` stays cheap and does not hard-require a BIDS stack at import time.

DEFAULT_FREESURFER_DERIVATIVE = "freesurfer"
_MEG_EXTENSIONS = (".fif",)


@dataclass
class BidsQuery:
    """Filters selecting which BIDS-MEG recordings to project."""

    subjects: Optional[Sequence[str]] = None
    sessions: Optional[Sequence[str]] = None
    tasks: Optional[Sequence[str]] = None
    runs: Optional[Sequence[str]] = None
    acquisitions: Optional[Sequence[str]] = None
    extensions: Sequence[str] = field(default_factory=lambda: list(_MEG_EXTENSIONS))


def _strip_prefix(value: Optional[str], prefix: str) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    return text[len(prefix):] if text.startswith(prefix) else text


def _resolve_subjects_dir(bids_root: str, subjects_dir: Optional[str], freesurfer_deriv: str) -> str:
    if subjects_dir:
        return os.path.abspath(subjects_dir)
    return os.path.abspath(os.path.join(bids_root, "derivatives", freesurfer_deriv))


def _is_later_split(bids_path) -> bool:
    """True for split-02 onwards. MNE reads a split recording whole from its first part."""
    split = bids_path.split
    return split not in (None, "") and str(split).lstrip("0") != "1"


def _bids_bad_channels(bids_path) -> list[str]:
    """Channels whose status is 'bad' in the recording's ``channels.tsv``.

    BIDS keeps bad-channel marks in ``channels.tsv``, not in the FIF header, so reading
    the FIF alone would project channels the dataset marks as bad.
    """
    channels_tsv = bids_path.copy().update(suffix="channels", extension=".tsv", split=None)
    path = str(channels_tsv.fpath)
    if not os.path.exists(path):
        return []

    import pandas as pd

    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "name" not in table.columns or "status" not in table.columns:
        return []
    return [
        str(name)
        for name, status in zip(table["name"], table["status"])
        if str(status).strip().lower() == "bad"
    ]


def _sidecar_trans_path(fif_path: str) -> Optional[str]:
    """Return a ``*_trans.fif`` sitting beside the MEG file, if present."""
    base = fif_path
    for suffix in ("_meg.fif", "_raw.fif", ".fif"):
        if base.endswith(suffix):
            stem = base[: -len(suffix)]
            for candidate in (f"{stem}_trans.fif", f"{stem}-trans.fif"):
                if os.path.exists(candidate):
                    return candidate
            break
    return None


def _resolve_trans_path(
    bids_path,
    *,
    fif_path: str,
    fs_subject: str,
    subjects_dir: str,
    trans: str,
    trans_cache_dir: str,
) -> str:
    """Resolve a head->MRI transform file path for one recording.

    ``trans`` is one of ``"auto"`` (sidecar then landmarks), ``"sidecar"``, or
    ``"landmarks"``.
    """
    mode = str(trans).strip().lower()
    if mode not in {"auto", "sidecar", "landmarks"}:
        raise ValueError(f"Unsupported trans mode {trans!r}; expected auto/sidecar/landmarks")

    if mode in {"auto", "sidecar"}:
        sidecar = _sidecar_trans_path(fif_path)
        if sidecar is not None:
            return sidecar
        if mode == "sidecar":
            raise FileNotFoundError(
                f"No *_trans.fif sidecar found next to {fif_path}. Provide one or use "
                "trans='auto'/'landmarks' to compute it from BIDS anatomical landmarks."
            )

    # Compute from BIDS anatomical landmarks / coordsystem and cache as a trans.fif.
    import mne
    from mne_bids import get_head_mri_trans

    os.makedirs(trans_cache_dir, exist_ok=True)
    cached = os.path.join(trans_cache_dir, f"{bids_path.basename}_trans.fif")
    if os.path.exists(cached):
        return cached
    try:
        head_mri_t = get_head_mri_trans(
            bids_path,
            fs_subject=fs_subject,
            fs_subjects_dir=subjects_dir,
        )
    except Exception as exc:  # pragma: no cover - depends on dataset contents
        raise FileNotFoundError(
            f"Could not resolve a head->MRI transform for {bids_path.basename}: {exc}. "
            "Add a *_trans.fif sidecar next to the MEG file, or ensure the dataset "
            "carries anatomical landmarks (a *_coordsystem.json / T1w with fiducials)."
        ) from exc
    mne.write_trans(cached, head_mri_t, overwrite=True)
    return cached


def load_subject_specs_from_bids(
    bids_root: str,
    *,
    subjects: Optional[Sequence[str]] = None,
    sessions: Optional[Sequence[str]] = None,
    tasks: Optional[Sequence[str]] = None,
    runs: Optional[Sequence[str]] = None,
    acquisitions: Optional[Sequence[str]] = None,
    datatype: str = "meg",
    subjects_dir: Optional[str] = None,
    freesurfer_deriv: str = DEFAULT_FREESURFER_DERIVATIVE,
    trans: str = "auto",
    trans_cache_dir: Optional[str] = None,
) -> list[SubjectProjectionSpec]:
    """Build per-subject projection specs from a BIDS-MEG dataset.

    Parameters
    ----------
    bids_root
        Root of the BIDS dataset (the directory holding ``dataset_description.json``).
    subjects, sessions, tasks, runs, acquisitions
        Optional entity filters (label strings without the ``sub-``/``ses-`` prefixes).
    subjects_dir
        FreeSurfer subjects directory. Defaults to ``<bids_root>/derivatives/freesurfer``.
    freesurfer_deriv
        Name of the FreeSurfer derivative pipeline folder (used only when ``subjects_dir``
        is not given).
    trans
        Coregistration source: ``"auto"`` (sidecar then landmarks), ``"sidecar"``, or
        ``"landmarks"``.
    trans_cache_dir
        Where computed trans files are written when derived from BIDS landmarks. Defaults
        to a temporary directory.

    Returns
    -------
    list[SubjectProjectionSpec]
        One spec per subject, with one :class:`SensorMatrixSpec` per matching recording.
        Each item's ``metadata['bids_entities']`` carries the BIDS entities so downstream
        writers can name derivative outputs correctly.
    """
    from mne_bids import find_matching_paths

    bids_root = os.path.abspath(bids_root)
    if not os.path.isdir(bids_root):
        raise FileNotFoundError(f"BIDS root not found: {bids_root}")

    resolved_subjects_dir = _resolve_subjects_dir(bids_root, subjects_dir, freesurfer_deriv)
    cache_dir = trans_cache_dir or tempfile.mkdtemp(prefix="opm_source_trans_")

    paths = find_matching_paths(
        bids_root,
        subjects=list(subjects) if subjects else None,
        sessions=list(sessions) if sessions else None,
        tasks=list(tasks) if tasks else None,
        runs=list(runs) if runs else None,
        acquisitions=list(acquisitions) if acquisitions else None,
        datatypes=datatype,
        suffixes="meg",
        extensions=list(_MEG_EXTENSIONS),
    )
    if not paths:
        raise FileNotFoundError(
            f"No MEG recordings ({'/'.join(_MEG_EXTENSIONS)}) matched the query in {bids_root}."
        )

    specs_by_subject: dict[str, SubjectProjectionSpec] = {}
    for bids_path in paths:
        if _is_later_split(bids_path):
            continue
        sub = _strip_prefix(bids_path.subject, "sub-")
        fs_subject = f"sub-{sub}"
        fs_dir = os.path.join(resolved_subjects_dir, fs_subject)
        if not os.path.isdir(fs_dir):
            raise FileNotFoundError(
                f"Missing FreeSurfer anatomy for sub-{sub}: {fs_dir}. Expected recon-all "
                f"output at <subjects_dir>/{fs_subject} (default "
                f"<bids_root>/derivatives/{freesurfer_deriv})."
            )

        fif_path = str(bids_path.fpath)
        trans_path = _resolve_trans_path(
            bids_path,
            fif_path=fif_path,
            fs_subject=fs_subject,
            subjects_dir=resolved_subjects_dir,
            trans=trans,
            trans_cache_dir=cache_dir,
        )

        entities = {
            "subject": sub,
            "session": _strip_prefix(bids_path.session, "ses-"),
            "task": bids_path.task,
            "run": bids_path.run,
            "acquisition": bids_path.acquisition,
            "processing": bids_path.processing,
            "datatype": bids_path.datatype,
        }
        item = SensorMatrixSpec(
            name=bids_path.basename,
            trans_path=trans_path,
            fif_path=fif_path,
            fif_kind="raw",
            metadata={"bids_entities": entities, "bids_root": bids_root},
            bad_channels=_bids_bad_channels(bids_path),
        )

        spec = specs_by_subject.get(sub)
        if spec is None:
            spec = SubjectProjectionSpec(
                subject=f"sub-{sub}",
                subject_dir=resolved_subjects_dir,
                fs_subject=fs_subject,
                items=[],
            )
            specs_by_subject[sub] = spec
        spec.items.append(item)

    return [specs_by_subject[sub] for sub in sorted(specs_by_subject)]
