"""Tests for the BIDS input adapter and BIDS-Derivatives ROI writer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import pytest

from opm_source_toolbox.bids_derivatives import (
    _bids_stem,
    ensure_dataset_description,
    write_roi_timeseries,
)
from opm_source_toolbox.sensor_to_roi import (
    RoiProjectionResult,
    SensorMatrixSpec,
    SourceProjectionConfig,
    SubjectProjectionSpec,
)


def _fake_result(n_rois: int = 3, n_times: int = 5) -> RoiProjectionResult:
    data = np.arange(n_rois * n_times, dtype=float).reshape(n_rois, n_times)
    return RoiProjectionResult(
        item_name="sub-01_task-rest_meg",
        roi_names=[f"ROI{i:02d}" for i in range(n_rois)],
        data=data,
        source_file="/tmp/sub-01_task-rest_meg.fif",
        geometry_info_file="/tmp/sub-01_task-rest_meg.fif",
        trans_path="/tmp/sub-01_task-rest_trans.fif",
        n_input_channels=10,
        n_used_channels=9,
    )


def test_bids_stem_orders_entities() -> None:
    stem = _bids_stem(
        {"subject": "01", "session": "1", "task": "rest", "run": "2", "acquisition": None},
        desc="Schaefer200",
    )
    assert stem == "sub-01_ses-1_task-rest_run-2_desc-Schaefer200_timeseries"


def test_ensure_dataset_description_is_valid_derivative(tmp_path: Path) -> None:
    deriv = tmp_path / "derivatives" / "opm-source-roi"
    path = ensure_dataset_description(
        str(deriv),
        pipeline_name="opm-source-roi",
        pipeline_version="9.9.9",
        source_bids_root="/data/bids",
    )
    payload = json.loads(Path(path).read_text())
    assert payload["DatasetType"] == "derivative"
    assert payload["GeneratedBy"][0]["Name"] == "opm-source-roi"
    assert payload["GeneratedBy"][0]["Version"] == "9.9.9"
    assert payload["SourceDatasets"][0]["URI"].endswith("/data/bids")


def test_write_roi_timeseries_roundtrips(tmp_path: Path) -> None:
    deriv = tmp_path / "derivatives" / "opm-source-roi"
    ensure_dataset_description(str(deriv), pipeline_name="opm-source-roi")
    result = _fake_result(n_rois=3, n_times=5)
    tsv_path = write_roi_timeseries(
        result,
        deriv_root=str(deriv),
        entities={"subject": "01", "session": "1", "task": "rest", "run": None, "datatype": "meg"},
        parc="Schaefer2018_200Parcels_7Networks_order",
        sfreq_hz=250.0,
        start_time_s=0.0,
    )
    tsv = Path(tsv_path)
    # Correct BIDS derivative location + name.
    assert tsv.parent == deriv / "sub-01" / "ses-1" / "meg"
    assert tsv.name == (
        "sub-01_ses-1_task-rest_desc-Schaefer2018200Parcels7Networksorder_timeseries.tsv"
    )
    # TSV: rows = time points, cols = ROIs; header row = ROI names.
    with tsv.open() as f:
        header = f.readline().rstrip("\n").split("\t")
    assert header == result.roi_names
    values = np.loadtxt(tsv, delimiter="\t", skiprows=1)
    assert values.shape == (5, 3)
    np.testing.assert_allclose(values, result.data.T)
    # JSON sidecar.
    sidecar = json.loads(tsv.with_suffix(".json").read_text())
    assert sidecar["SamplingFrequency"] == 250.0
    assert sidecar["StartTime"] == 0.0
    assert sidecar["Columns"] == result.roi_names
    assert sidecar["Atlas"] == "Schaefer2018_200Parcels_7Networks_order"


def _write_synthetic_bids_meg(bids_root: Path) -> "object":
    """Write a minimal single-subject BIDS-MEG dataset; return the BIDSPath or None."""
    mne_bids = pytest.importorskip("mne_bids")
    rng = np.random.default_rng(0)
    info = mne.create_info([f"MEG{i:03d}" for i in range(6)], sfreq=200.0, ch_types="mag")
    info["line_freq"] = 50.0
    raw = mne.io.RawArray(rng.standard_normal((6, 400)) * 1e-12, info, verbose=False)
    bids_path = mne_bids.BIDSPath(
        subject="01", task="rest", datatype="meg", suffix="meg",
        extension=".fif", root=str(bids_root),
    )
    try:
        mne_bids.write_raw_bids(
            raw, bids_path, overwrite=True, allow_preload=True, format="FIF", verbose=False
        )
    except Exception as exc:  # pragma: no cover - depends on mne-bids internals
        pytest.skip(f"write_raw_bids unavailable for synthetic MEG: {exc}")
    return bids_path


def test_load_subject_specs_from_bids_with_trans_sidecar(tmp_path: Path) -> None:
    pytest.importorskip("mne_bids")
    from opm_source_toolbox.bids_io import load_subject_specs_from_bids

    bids_root = tmp_path / "bids"
    bids_path = _write_synthetic_bids_meg(bids_root)

    # FreeSurfer anatomy at the BIDS-standard derivative location.
    fs_dir = bids_root / "derivatives" / "freesurfer" / "sub-01"
    fs_dir.mkdir(parents=True, exist_ok=True)

    # A trans sidecar next to the MEG file so 'sidecar'/'auto' resolves without landmarks.
    meg_fif = Path(str(bids_path.fpath))
    stem = meg_fif.name[: -len("_meg.fif")]
    trans_sidecar = meg_fif.parent / f"{stem}_trans.fif"
    mne.write_trans(str(trans_sidecar), mne.transforms.Transform("head", "mri"), overwrite=True)

    specs = load_subject_specs_from_bids(str(bids_root), trans="sidecar")
    assert len(specs) == 1
    spec = specs[0]
    assert spec.subject == "sub-01"
    assert spec.fs_subject == "sub-01"
    assert Path(spec.subject_dir) == bids_root / "derivatives" / "freesurfer"
    assert len(spec.items) == 1
    item = spec.items[0]
    assert Path(item.fif_path) == meg_fif
    assert Path(item.trans_path) == trans_sidecar
    ent = item.metadata["bids_entities"]
    assert ent["subject"] == "01" and ent["task"] == "rest"


def test_load_subject_specs_from_bids_errors_without_freesurfer(tmp_path: Path) -> None:
    pytest.importorskip("mne_bids")
    from opm_source_toolbox.bids_io import load_subject_specs_from_bids

    bids_root = tmp_path / "bids"
    _write_synthetic_bids_meg(bids_root)  # no derivatives/freesurfer created
    with pytest.raises(FileNotFoundError, match="FreeSurfer"):
        load_subject_specs_from_bids(str(bids_root), trans="sidecar")


def _bids_dataset_with_anatomy(tmp_path: Path):
    """Synthetic BIDS-MEG dataset with FreeSurfer dir and trans sidecar; returns (root, path)."""
    bids_root = tmp_path / "bids"
    bids_path = _write_synthetic_bids_meg(bids_root)
    (bids_root / "derivatives" / "freesurfer" / "sub-01").mkdir(parents=True, exist_ok=True)
    meg_fif = Path(str(bids_path.fpath))
    trans = meg_fif.parent / f"{meg_fif.name[: -len('_meg.fif')]}_trans.fif"
    mne.write_trans(str(trans), mne.transforms.Transform("head", "mri"), overwrite=True)
    return bids_root, bids_path


def _fake_inverse(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    """Replace anatomy set-up and the forward/inverse step; record what they receive."""
    monkeypatch.setattr("opm_source_toolbox.sensor_to_roi.setup_subject_source_space", lambda **_: "src")
    monkeypatch.setattr(
        "opm_source_toolbox.sensor_to_roi.load_atlas_labels",
        lambda **_: [SimpleNamespace(name="ROI_A"), SimpleNamespace(name="ROI_B")],
    )

    def _build(**kwargs):
        calls.append(kwargs)
        return None, {"kind": "mne", "conductor_kind": "bem"}

    monkeypatch.setattr("opm_source_toolbox.sensor_to_roi.build_run_inverse_operator", _build)
    monkeypatch.setattr(
        "opm_source_toolbox.sensor_to_roi.extract_condition_roi_timecourses",
        lambda **kw: kw["data"][:2],
    )


def test_bids_export_supports_offtag_noise_covariance(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("mne_bids")
    from opm_source_toolbox.bids_derivatives import export_bids_derivatives
    from opm_source_toolbox.bids_io import load_subject_specs_from_bids

    bids_root, _ = _bids_dataset_with_anatomy(tmp_path)
    calls: list = []
    _fake_inverse(monkeypatch, calls)
    specs = load_subject_specs_from_bids(str(bids_root), trans="sidecar")
    deriv = tmp_path / "deriv"

    export_bids_derivatives(specs, str(deriv), SourceProjectionConfig(noise_cov_kind="offtag"))

    # 400 samples at 200 Hz: 0.5 Hz bins; 15-35 Hz minus 22-27 Hz keeps 30 bins, each
    # giving a real and an imaginary sample. An ad hoc fallback would carry nfree=1.
    assert calls[0]["noise_cov"]["nfree"] == 60
    sidecar = json.loads(next(deriv.rglob("*_timeseries.json")).read_text())
    assert sidecar["SourceProjectionSettings"]["noise_cov_kind"] == "offtag"
    assert sidecar["Sources"]["ConductorKindUsed"] == "bem"


def test_bids_bad_channels_from_channels_tsv_are_excluded(tmp_path: Path, monkeypatch) -> None:
    mne_bids = pytest.importorskip("mne_bids")
    from opm_source_toolbox.bids_derivatives import export_bids_derivatives
    from opm_source_toolbox.bids_io import load_subject_specs_from_bids

    bids_root, bids_path = _bids_dataset_with_anatomy(tmp_path)
    mne_bids.mark_channels(bids_path, ch_names=["MEG002"], status="bad", verbose=False)
    calls: list = []
    _fake_inverse(monkeypatch, calls)

    specs = load_subject_specs_from_bids(str(bids_root), trans="sidecar")
    export_bids_derivatives(specs, str(tmp_path / "deriv"), SourceProjectionConfig())

    assert specs[0].items[0].bad_channels == ["MEG002"]
    assert "MEG002" not in calls[0]["ch_names"]
    assert len(calls[0]["ch_names"]) == 5


def test_bids_stem_keeps_processing_entity() -> None:
    stem = _bids_stem(
        {"subject": "01", "task": "rest", "run": "2", "processing": "sss"},
        desc="Schaefer200",
    )
    assert stem == "sub-01_task-rest_run-2_proc-sss_desc-Schaefer200_timeseries"


def test_bids_export_refuses_two_recordings_with_one_output_name(tmp_path: Path) -> None:
    from opm_source_toolbox.bids_derivatives import export_bids_derivatives

    entities = {"subject": "01", "task": "rest", "datatype": "meg"}
    items = [
        SensorMatrixSpec(name=name, trans_path="t.fif", fif_path=f"{name}.fif",
                         metadata={"bids_entities": dict(entities)})
        for name in ("first", "second")
    ]
    subject = SubjectProjectionSpec(subject="sub-01", subject_dir=str(tmp_path), items=items)

    with pytest.raises(ValueError, match="would both be written"):
        export_bids_derivatives([subject], str(tmp_path / "deriv"), SourceProjectionConfig())
    assert not (tmp_path / "deriv").exists()  # refused before anything was written


@pytest.mark.parametrize(
    ("split", "later"),
    [(None, False), ("01", False), ("1", False), ("02", True), ("10", True)],
)
def test_only_the_first_part_of_a_split_recording_is_projected(split, later) -> None:
    from opm_source_toolbox.bids_io import _is_later_split

    assert _is_later_split(SimpleNamespace(split=split)) is later
