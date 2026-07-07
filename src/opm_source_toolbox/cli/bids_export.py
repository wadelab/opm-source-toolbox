"""Project a BIDS-MEG dataset into a BIDS-Derivatives tree of ROI time series."""

from __future__ import annotations

import argparse
import os

from opm_source_toolbox import __version__
from opm_source_toolbox.bids_derivatives import export_bids_derivatives
from opm_source_toolbox.bids_io import load_subject_specs_from_bids
from opm_source_toolbox.sensor_to_roi import SourceProjectionConfig


def _csv_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item for item in (part.strip() for part in value.split(",")) if item]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Read a BIDS-MEG dataset and write atlas ROI source time series as a "
            "BIDS-Derivatives dataset."
        )
    )
    ap.add_argument("--bids-root", required=True, help="Root of the BIDS dataset")
    ap.add_argument(
        "--deriv-name",
        default="opm-source-roi",
        help="Derivative pipeline name; outputs go to <bids-root>/derivatives/<deriv-name>",
    )
    ap.add_argument(
        "--deriv-root",
        default=None,
        help="Explicit output derivatives root (overrides --deriv-name location)",
    )
    # BIDS entity filters (comma-separated label lists).
    ap.add_argument("--subjects", default=None, help="Comma-separated subject labels (no 'sub-')")
    ap.add_argument("--sessions", default=None, help="Comma-separated session labels")
    ap.add_argument("--tasks", default=None, help="Comma-separated task labels")
    ap.add_argument("--runs", default=None, help="Comma-separated run labels")
    ap.add_argument("--acquisitions", default=None, help="Comma-separated acquisition labels")
    # Anatomy + coregistration.
    ap.add_argument(
        "--subjects-dir",
        default=None,
        help="FreeSurfer subjects dir; defaults to <bids-root>/derivatives/freesurfer",
    )
    ap.add_argument(
        "--freesurfer-deriv",
        default="freesurfer",
        help="FreeSurfer derivative folder name (used only if --subjects-dir is unset)",
    )
    ap.add_argument(
        "--trans",
        choices=("auto", "sidecar", "landmarks"),
        default="auto",
        help="Coregistration source: *_trans.fif sidecar, BIDS landmarks, or auto",
    )
    ap.add_argument("--trans-cache-dir", default=None, help="Where computed trans files are cached")
    # Source-projection settings.
    ap.add_argument("--atlas-parc", default="Schaefer2018_200Parcels_7Networks_order")
    ap.add_argument("--atlas-subject", default=None)
    ap.add_argument("--atlas-subjects-dir", default=None)
    ap.add_argument("--source-spacing", default="ico3")
    ap.add_argument("--inverse-kind", choices=("mne", "lcmv"), default="mne")
    ap.add_argument("--mne-method", choices=("MNE", "dSPM", "sLORETA", "eLORETA"), default="MNE")
    ap.add_argument("--mne-pick-ori", choices=("normal", "none"), default="normal")
    ap.add_argument("--label-mode", default="pca_flip")
    ap.add_argument("--estimate-covariance", action="store_true")
    ap.add_argument("--covariance-scope", choices=("per_item", "per_subject"), default="per_item")
    ap.add_argument("--covariance-fallback", choices=("identity", "adhoc"), default="identity")
    ap.add_argument("--snr", type=float, default=3.0)
    ap.add_argument("--loose", type=float, default=0.2)
    ap.add_argument("--depth", type=float, default=0.8)
    ap.add_argument("--conductor-kind", choices=("auto", "bem", "sphere"), default="auto")

    args = ap.parse_args()

    config = SourceProjectionConfig(
        atlas_parc=args.atlas_parc,
        atlas_subject=args.atlas_subject,
        atlas_subjects_dir=args.atlas_subjects_dir,
        source_spacing=args.source_spacing,
        inverse_kind=args.inverse_kind,
        mne_method=args.mne_method,
        mne_pick_ori=args.mne_pick_ori,
        label_mode=args.label_mode,
        estimate_covariance=bool(args.estimate_covariance),
        covariance_scope=args.covariance_scope,
        covariance_fallback=args.covariance_fallback,
        snr=float(args.snr),
        loose=float(args.loose),
        depth=float(args.depth),
        conductor_kind=args.conductor_kind,
    )

    subject_specs = load_subject_specs_from_bids(
        args.bids_root,
        subjects=_csv_list(args.subjects),
        sessions=_csv_list(args.sessions),
        tasks=_csv_list(args.tasks),
        runs=_csv_list(args.runs),
        acquisitions=_csv_list(args.acquisitions),
        subjects_dir=args.subjects_dir,
        freesurfer_deriv=args.freesurfer_deriv,
        trans=args.trans,
        trans_cache_dir=args.trans_cache_dir,
    )

    deriv_root = args.deriv_root or os.path.join(
        os.path.abspath(args.bids_root), "derivatives", args.deriv_name
    )
    out = export_bids_derivatives(
        subject_specs,
        deriv_root=deriv_root,
        config=config,
        pipeline_name=args.deriv_name,
        pipeline_version=__version__,
        source_bids_root=os.path.abspath(args.bids_root),
    )
    n_items = sum(len(spec.items) for spec in subject_specs)
    print(f"BIDS derivatives written for {len(subject_specs)} subject(s), {n_items} recording(s): {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
