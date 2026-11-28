"""Atlas import helpers for importing annotation-based atlases into a subjects directory."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import shutil
from typing import Callable, Optional
import warnings

from .core import (
    DEFAULT_ATLAS_PARC,
    _find_packaged_annotation_paths,
    _infer_atlas_subject_from_annotation,
    default_atlas_subjects_dir,
)


@dataclass
class AtlasFetchResult:
    atlas_name: str
    atlas_parc: str
    atlas_subject: str
    atlas_subjects_dir: str
    label_dir: str
    atlas_paths: list[str]
    source: str
    # Where the atlas subject's surfaces were found or put; None if they are missing.
    surfaces_dir: Optional[str] = None


# Loading atlas labels reads each label's vertex positions from the white surface and
# morphs labels onto a participant through the sphere registration.
_REQUIRED_SURFACES = ("lh.white", "rh.white", "lh.sphere.reg", "rh.sphere.reg")


def atlas_subject_has_surfaces(subjects_dir: Optional[str], subject: str) -> bool:
    """True when ``<subjects_dir>/<subject>/surf`` holds the surfaces label loading needs."""
    if not subjects_dir:
        return False
    surf_dir = os.path.join(subjects_dir, subject, "surf")
    return all(os.path.exists(os.path.join(surf_dir, name)) for name in _REQUIRED_SURFACES)


def ensure_atlas_subject_surfaces(subjects_dir: str, subject: str) -> Optional[str]:
    """Make sure the atlas subject has surfaces; download fsaverage's when they are missing.

    Annotation files alone are not enough to load an atlas. Returns the subjects dir
    that holds the surfaces, or None (with a warning) when they are missing and cannot
    be downloaded, which is the case for any subject other than ``fsaverage``.
    """
    # Loading searches more places than the install target (SUBJECTS_DIR, for one), so
    # a FreeSurfer user who already has the subject needs no download.
    for candidate in (subjects_dir, default_atlas_subjects_dir()):
        if atlas_subject_has_surfaces(candidate, subject):
            return str(candidate)

    if subject != "fsaverage":
        warnings.warn(
            f"Atlas subject '{subject}' has no surfaces ({', '.join(_REQUIRED_SURFACES)}) "
            f"under {subjects_dir}. Labels cannot be loaded until a FreeSurfer copy of "
            f"'{subject}' is available there or under SUBJECTS_DIR.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    import mne

    mne.datasets.fetch_fsaverage(subjects_dir=subjects_dir, verbose=False)
    if not atlas_subject_has_surfaces(subjects_dir, subject):
        raise RuntimeError(f"fetch_fsaverage did not install the surfaces under {subjects_dir}")
    return str(subjects_dir)


def _annotation_pair_from_source_dir(source_dir: str, atlas_parc: str) -> tuple[str, str]:
    paths = [
        os.path.join(source_dir, f"lh.{atlas_parc}.annot"),
        os.path.join(source_dir, f"rh.{atlas_parc}.annot"),
    ]
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"Missing annotation files for atlas_parc={atlas_parc} in {source_dir}: {missing}"
        )
    return str(paths[0]), str(paths[1])


def import_annotation_pair(
    *,
    atlas_name: str,
    atlas_parc: str,
    lh_annot_path: str,
    rh_annot_path: str,
    atlas_subject: Optional[str] = None,
    atlas_subjects_dir: Optional[str] = None,
    force: bool = False,
    source: Optional[str] = None,
) -> AtlasFetchResult:
    inferred_subject = atlas_subject or _infer_atlas_subject_from_annotation(lh_annot_path)
    if not inferred_subject:
        raise ValueError(
            "Could not infer atlas_subject from the left-hemisphere annotation; pass --atlas-subject explicitly"
        )

    subjects_dir = default_atlas_subjects_dir(atlas_subjects_dir, create=True)
    if not subjects_dir:
        raise RuntimeError("Could not resolve a writable atlas_subjects_dir")

    label_dir = os.path.join(subjects_dir, inferred_subject, "label")
    os.makedirs(label_dir, exist_ok=True)
    out_paths = [
        os.path.join(label_dir, f"lh.{atlas_parc}.annot"),
        os.path.join(label_dir, f"rh.{atlas_parc}.annot"),
    ]
    for src, dst in zip((lh_annot_path, rh_annot_path), out_paths):
        if os.path.exists(dst) and not force:
            continue
        shutil.copy2(src, dst)

    return AtlasFetchResult(
        atlas_name=str(atlas_name),
        atlas_parc=str(atlas_parc),
        atlas_subject=str(inferred_subject),
        atlas_subjects_dir=str(subjects_dir),
        label_dir=str(label_dir),
        atlas_paths=[str(path) for path in out_paths],
        source=str(source or "annotation-pair"),
    )


def fetch_schaefer_annotations(
    *,
    atlas_parc: str = DEFAULT_ATLAS_PARC,
    atlas_subject: Optional[str] = None,
    atlas_subjects_dir: Optional[str] = None,
    source_dir: Optional[str] = None,
    force: bool = False,
) -> AtlasFetchResult:
    if source_dir:
        lh_annot_path, rh_annot_path = _annotation_pair_from_source_dir(source_dir, atlas_parc)
        source = os.path.abspath(source_dir)
    else:
        packaged_paths = _find_packaged_annotation_paths(atlas_parc)
        if not packaged_paths:
            raise FileNotFoundError(
                f"No packaged Schaefer annotations found for atlas_parc={atlas_parc}"
            )
        lh_annot_path, rh_annot_path = packaged_paths
        source = "packaged-schaefer"

    return import_annotation_pair(
        atlas_name="schaefer",
        atlas_parc=atlas_parc,
        lh_annot_path=lh_annot_path,
        rh_annot_path=rh_annot_path,
        atlas_subject=atlas_subject,
        atlas_subjects_dir=atlas_subjects_dir,
        force=force,
        source=source,
    )


def fetch_atlas(
    atlas_name: str,
    *,
    atlas_parc: str = DEFAULT_ATLAS_PARC,
    atlas_subject: Optional[str] = None,
    atlas_subjects_dir: Optional[str] = None,
    source_dir: Optional[str] = None,
    lh_annot_path: Optional[str] = None,
    rh_annot_path: Optional[str] = None,
    force: bool = False,
    fetch_surfaces: bool = True,
) -> AtlasFetchResult:
    """Install an atlas so it can be loaded.

    Copies the annotation pair into the atlas subject's ``label`` dir and, with
    ``fetch_surfaces`` (the default), makes sure that subject also has the surfaces
    label loading needs, downloading fsaverage's when they are missing. The lower-level
    :func:`fetch_schaefer_annotations` and :func:`import_annotation_pair` copy the
    annotation files only.
    """
    normalized_name = str(atlas_name).strip().lower()
    fetchers: dict[str, Callable[[], AtlasFetchResult]] = {
        "schaefer": lambda: fetch_schaefer_annotations(
            atlas_parc=atlas_parc,
            atlas_subject=atlas_subject,
            atlas_subjects_dir=atlas_subjects_dir,
            source_dir=source_dir,
            force=force,
        ),
        "annotation-pair": lambda: import_annotation_pair(
            atlas_name="annotation-pair",
            atlas_parc=atlas_parc,
            lh_annot_path=str(lh_annot_path),
            rh_annot_path=str(rh_annot_path),
            atlas_subject=atlas_subject,
            atlas_subjects_dir=atlas_subjects_dir,
            force=force,
            source="annotation-pair",
        ),
        "annot-pair": lambda: import_annotation_pair(
            atlas_name="annot-pair",
            atlas_parc=atlas_parc,
            lh_annot_path=str(lh_annot_path),
            rh_annot_path=str(rh_annot_path),
            atlas_subject=atlas_subject,
            atlas_subjects_dir=atlas_subjects_dir,
            force=force,
            source="annotation-pair",
        ),
    }
    if normalized_name in {"annotation-pair", "annot-pair"}:
        if not lh_annot_path or not rh_annot_path:
            raise ValueError("annotation-pair fetch requires both lh_annot_path and rh_annot_path")
    fetcher = fetchers.get(normalized_name)
    if fetcher is None:
        raise ValueError(f"Unsupported atlas fetcher: {atlas_name}")
    result = fetcher()
    if not fetch_surfaces:
        return result
    return replace(
        result,
        surfaces_dir=ensure_atlas_subject_surfaces(result.atlas_subjects_dir, result.atlas_subject),
    )


def fetch_atlas_to_path(
    atlas_name: str,
    *,
    target_dir: str | Path,
    atlas_parc: str = DEFAULT_ATLAS_PARC,
    atlas_subject: Optional[str] = None,
    source_dir: Optional[str] = None,
    lh_annot_path: Optional[str] = None,
    rh_annot_path: Optional[str] = None,
    force: bool = False,
    fetch_surfaces: bool = True,
) -> AtlasFetchResult:
    return fetch_atlas(
        atlas_name,
        atlas_parc=atlas_parc,
        atlas_subject=atlas_subject,
        atlas_subjects_dir=str(target_dir),
        source_dir=source_dir,
        lh_annot_path=lh_annot_path,
        rh_annot_path=rh_annot_path,
        force=force,
        fetch_surfaces=fetch_surfaces,
    )
