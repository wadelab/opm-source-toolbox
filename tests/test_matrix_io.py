"""Round-trip tests for the CSV and NPZ matrix readers and writers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from opm_source_toolbox.core import (
    load_matrix_csv,
    load_matrix_npz,
    write_matrix_csv,
    write_matrix_npz,
)


def test_csv_roundtrip_keeps_time_order_past_1000_samples(tmp_path: Path) -> None:
    # A text sort of t000..t1199 puts t1000 between t100 and t101.
    data = np.arange(3 * 1200, dtype=float).reshape(3, 1200)
    path = tmp_path / "matrix.csv"
    write_matrix_csv(str(path), "roi_name", ["a", "b", "c"], data)

    names, loaded = load_matrix_csv(str(path), "roi_name")

    assert names == ["a", "b", "c"]
    np.testing.assert_array_equal(loaded, data)


def test_csv_reader_orders_shuffled_numbered_columns(tmp_path: Path) -> None:
    path = tmp_path / "shuffled.csv"
    pd.DataFrame({"ch_name": ["x"], "t2": [2.0], "t10": [10.0], "t0": [0.0], "t1": [1.0]}).to_csv(
        path, index=False
    )

    _, loaded = load_matrix_csv(str(path), "ch_name")

    np.testing.assert_array_equal(loaded, [[0.0, 1.0, 2.0, 10.0]])


def test_csv_reader_keeps_file_order_for_other_column_names(tmp_path: Path) -> None:
    path = tmp_path / "named.csv"
    pd.DataFrame({"ch_name": ["x"], "t_b": [2.0], "t_a": [1.0]}).to_csv(path, index=False)

    _, loaded = load_matrix_csv(str(path), "ch_name")

    np.testing.assert_array_equal(loaded, [[2.0, 1.0]])


def test_csv_reader_never_reads_the_name_column_as_time(tmp_path: Path) -> None:
    path = tmp_path / "tag.csv"
    pd.DataFrame({"tag": ["x", "y"], "t000": [1.0, 2.0], "t001": [3.0, 4.0]}).to_csv(
        path, index=False
    )

    names, loaded = load_matrix_csv(str(path), "tag")

    assert names == ["x", "y"]
    np.testing.assert_array_equal(loaded, [[1.0, 3.0], [2.0, 4.0]])


def test_npz_roundtrip_past_1000_samples(tmp_path: Path) -> None:
    data = np.arange(2 * 1500, dtype=float).reshape(2, 1500)
    path = tmp_path / "matrix.npz"
    write_matrix_npz(str(path), "roi_name", ["a", "b"], data)

    names, loaded = load_matrix_npz(str(path), "roi_name")

    assert names == ["a", "b"]
    np.testing.assert_array_equal(loaded, data)
