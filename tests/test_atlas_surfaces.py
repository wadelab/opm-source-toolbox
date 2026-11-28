"""fetch_atlas must leave an atlas that can be loaded, not just its annotation files."""

from __future__ import annotations

from pathlib import Path

import mne
import pytest

from opm_source_toolbox.atlas_fetch import fetch_atlas

SURFACES = ("lh.white", "rh.white", "lh.sphere.reg", "rh.sphere.reg")


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> list:
    """No other subjects dir on this machine may satisfy the check; record downloads."""
    for var in ("SUBJECTS_DIR", "FREESURFER_HOME", "OPM_SOURCE_ATLAS_SUBJECTS_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        "opm_source_toolbox.atlas_fetch.default_atlas_subjects_dir",
        lambda atlas_subjects_dir=None, create=False: atlas_subjects_dir,
    )
    downloads: list = []

    def _fake_fetch_fsaverage(subjects_dir=None, verbose=None):
        downloads.append(subjects_dir)
        surf = Path(subjects_dir) / "fsaverage" / "surf"
        surf.mkdir(parents=True, exist_ok=True)
        for name in SURFACES:
            (surf / name).write_bytes(b"")
        return str(Path(subjects_dir) / "fsaverage")

    monkeypatch.setattr(mne.datasets, "fetch_fsaverage", _fake_fetch_fsaverage)
    return downloads


def test_fetch_atlas_downloads_fsaverage_surfaces_when_missing(tmp_path: Path, isolated: list) -> None:
    subjects = tmp_path / "subjects"

    result = fetch_atlas("schaefer", atlas_subjects_dir=str(subjects))

    assert result.atlas_subject == "fsaverage"
    assert isolated == [str(subjects)]
    assert result.surfaces_dir == str(subjects)
    assert all((subjects / "fsaverage" / "surf" / name).exists() for name in SURFACES)


def test_fetch_atlas_skips_download_when_surfaces_exist(tmp_path: Path, isolated: list) -> None:
    subjects = tmp_path / "subjects"
    surf = subjects / "fsaverage" / "surf"
    surf.mkdir(parents=True)
    for name in SURFACES:
        (surf / name).write_bytes(b"")

    result = fetch_atlas("schaefer", atlas_subjects_dir=str(subjects))

    assert isolated == []
    assert result.surfaces_dir == str(subjects)


def test_fetch_atlas_can_copy_annotations_only(tmp_path: Path, isolated: list) -> None:
    result = fetch_atlas("schaefer", atlas_subjects_dir=str(tmp_path / "subjects"), fetch_surfaces=False)

    assert isolated == []
    assert result.surfaces_dir is None
    assert all(Path(path).exists() for path in result.atlas_paths)


def test_fetch_atlas_warns_for_a_subject_it_cannot_download(tmp_path: Path, isolated: list) -> None:
    # The packaged 400-parcel Schaefer annotation lives on fsaverage4.
    with pytest.warns(RuntimeWarning, match="fsaverage4"):
        result = fetch_atlas(
            "schaefer",
            atlas_parc="Schaefer2018_400Parcels_7Networks_order.fsaverage4",
            atlas_subjects_dir=str(tmp_path / "subjects"),
        )

    assert result.atlas_subject == "fsaverage4"
    assert isolated == []
    assert result.surfaces_dir is None
