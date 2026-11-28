"""Provenance, geometry and bad-channel handling in the per-subject exporter.

Only the forward/inverse step and the anatomy set-up are replaced with fakes, so the
real projection function, covariance set-up and metadata writer all run.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest

from opm_source_toolbox.sensor_to_roi import (
    SensorMatrixSpec,
    SourceProjectionConfig,
    SubjectProjectionSpec,
    export_subject_sensor_matrices,
    load_subject_specs_from_manifest,
)

CH_NAMES = ["MEG001", "MEG002", "MEG003"]


def _write_raw(path: Path, n_times: int = 400, sfreq: float = 200.0) -> None:
    info = mne.create_info(CH_NAMES, sfreq=sfreq, ch_types="mag")
    data = np.random.default_rng(0).standard_normal((len(CH_NAMES), n_times)) * 1e-12
    mne.io.RawArray(data, info, verbose=False).save(str(path), overwrite=True)


def _write_trans(path: Path) -> Path:
    mne.write_trans(str(path), mne.transforms.Transform("head", "mri"), overwrite=True)
    return path


@pytest.fixture
def fake_inverse(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace anatomy set-up and the forward/inverse step; record what they receive."""

    calls: dict = {"build": [], "conductor_kind": "sphere"}
    monkeypatch.setattr("opm_source_toolbox.sensor_to_roi.setup_subject_source_space", lambda **_: "src")
    monkeypatch.setattr(
        "opm_source_toolbox.sensor_to_roi.load_atlas_labels",
        lambda **_: [SimpleNamespace(name="ROI_A"), SimpleNamespace(name="ROI_B")],
    )

    def _build(**kwargs):
        calls["build"].append(kwargs)
        return None, {"kind": "mne", "conductor_kind": calls["conductor_kind"]}

    monkeypatch.setattr("opm_source_toolbox.sensor_to_roi.build_run_inverse_operator", _build)
    monkeypatch.setattr(
        "opm_source_toolbox.sensor_to_roi.extract_condition_roi_timecourses",
        lambda **kw: np.vstack([kw["data"].mean(axis=0), kw["data"].mean(axis=0)]),
    )
    return calls


def _subject(tmp_path: Path, **item_kwargs) -> SubjectProjectionSpec:
    subject_dir = tmp_path / "R9999"
    (subject_dir / "FS").mkdir(parents=True)
    fif_dir = tmp_path / "opm"
    fif_dir.mkdir()
    _write_raw(fif_dir / "run01_raw.fif")
    item = SensorMatrixSpec(
        name="run01",
        fif_path=str(fif_dir / "run01_raw.fif"),
        fif_kind="raw",
        trans_path=str(_write_trans(fif_dir / "run01_trans.fif")),
        **item_kwargs,
    )
    return SubjectProjectionSpec(subject="R9999", subject_dir=str(subject_dir), fs_subject="FS", items=[item])


def _export(tmp_path: Path, subject: SubjectProjectionSpec, config: SourceProjectionConfig) -> dict:
    out = export_subject_sensor_matrices(subject, out_root=str(tmp_path / "out"), config=config)
    return json.loads((Path(out) / "metadata.json").read_text(encoding="utf-8"))


def test_metadata_records_the_conductor_actually_used(tmp_path: Path, fake_inverse: dict) -> None:
    fake_inverse["conductor_kind"] = "sphere"  # what "auto" falls back to without a BEM

    meta = _export(tmp_path, _subject(tmp_path), SourceProjectionConfig(conductor_kind="auto"))

    assert meta["conductor_kind"] == "auto"  # requested
    assert meta["conductor_kinds_used"] == ["sphere"]
    assert meta["items"][0]["conductor_kind_used"] == "sphere"
    assert meta["items"][0]["bem_solution"] is None


def test_metadata_records_the_bem_solution_used(tmp_path: Path, fake_inverse: dict) -> None:
    subject = _subject(tmp_path)
    bem_dir = Path(subject.subject_dir) / "FS" / "bem"
    bem_dir.mkdir()
    (bem_dir / "FS-bem-sol.fif").write_bytes(b"")
    fake_inverse["conductor_kind"] = "bem"

    meta = _export(tmp_path, subject, SourceProjectionConfig(conductor_kind="bem"))

    assert meta["items"][0]["conductor_kind_used"] == "bem"
    assert meta["items"][0]["bem_solution"] == str(bem_dir / "FS-bem-sol.fif")


def test_metadata_records_every_inverse_setting(tmp_path: Path, fake_inverse: dict) -> None:
    config = SourceProjectionConfig(snr=2.0, loose=0.0, depth=0.5, mne_method="dSPM")

    settings = _export(tmp_path, _subject(tmp_path), config)["settings"]

    assert settings["snr"] == 2.0
    assert settings["lambda2"] == pytest.approx(0.25)
    assert settings["loose"] == 0.0
    assert settings["depth"] == 0.5
    assert settings["mne_method"] == "dSPM"
    assert settings["mne_version"] == mne.__version__
    assert settings["opm_source_toolbox_version"]


def test_coregistered_copy_is_used_everywhere_and_recorded(tmp_path: Path, fake_inverse: dict) -> None:
    subject = _subject(tmp_path)
    # A same-named FIF in subject_dir is the co-registered copy the forward model uses.
    coreg_copy = Path(subject.subject_dir) / "run01_raw.fif"
    shutil.copy(subject.items[0].fif_path, coreg_copy)

    meta = _export(tmp_path, subject, SourceProjectionConfig())

    assert fake_inverse["build"][0]["source_file"] == str(coreg_copy)
    assert meta["items"][0]["geometry_info_file"] == str(coreg_copy)
    assert meta["items"][0]["source_file"] == subject.items[0].fif_path


def test_bad_channels_are_dropped_and_recorded(tmp_path: Path, fake_inverse: dict) -> None:
    subject = _subject(tmp_path, bad_channels=["MEG002"])

    meta = _export(tmp_path, subject, SourceProjectionConfig())

    assert fake_inverse["build"][0]["ch_names"] == ["MEG001", "MEG003"]
    assert meta["items"][0]["n_input_channels"] == 2
    assert meta["items"][0]["bad_channels"] == ["MEG002"]


def test_manifest_bad_channels_inherit_from_subject_level(tmp_path: Path) -> None:
    manifest = {
        "subject": "R9999",
        "subject_dir": str(tmp_path),
        "trans_path": "trans.fif",
        "bad_channels": ["MEG002"],
        "items": [
            {"fif_path": "a_raw.fif"},
            {"fif_path": "b_raw.fif", "bad_channels": ["MEG003"]},
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    items = load_subject_specs_from_manifest(str(path))[0].items

    assert items[0].bad_channels == ["MEG002"]
    assert items[1].bad_channels == ["MEG003"]


def test_subject_without_items_is_refused(tmp_path: Path, fake_inverse: dict) -> None:
    subject = _subject(tmp_path)
    subject.items = []

    with pytest.raises(ValueError, match="no sensor items"):
        _export(tmp_path, subject, SourceProjectionConfig())


def test_csv_output_roundtrips_through_the_reader(tmp_path: Path, fake_inverse: dict) -> None:
    # 1,200 samples: long enough to have broken the old text-sorted CSV reader.
    from opm_source_toolbox.core import load_matrix_csv

    subject = _subject(tmp_path)
    _write_raw(Path(subject.items[0].fif_path), n_times=1200)
    out = export_subject_sensor_matrices(subject, out_root=str(tmp_path / "out"), config=SourceProjectionConfig())

    names, data = load_matrix_csv(str(Path(out) / "run01.csv"), "roi_name")
    raw = mne.io.read_raw_fif(subject.items[0].fif_path, verbose=False).get_data()

    assert names == ["ROI_A", "ROI_B"]
    np.testing.assert_allclose(data[0], raw.mean(axis=0))
    assert list(pd.read_csv(Path(out) / "run01.csv").columns[1:4]) == ["t000", "t001", "t002"]
