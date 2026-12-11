#!/usr/bin/env python3
"""Frozen SAE+CFS inference and nucleotide localization for Arabidopsis.

This script does NOT repeat contrastive feature search and does NOT fit or
calibrate anything on Arabidopsis.  It freezes all learned choices stored in a
previous ``cfs_summary.json``:

* the selected SAE feature IDs;
* the checkpoint-calibrated SAE inference threshold;
* the selected region aggregation;
* the region decision threshold chosen on the CFS discovery accessions.

The input HDF5 must contain one nucleotide-resolution Evo2 activation matrix
per indexed region, with shape ``[nucleotides, d_in]``.  It must have been
produced with the same Evo2 model, layer, slicing, and orientation conventions
as the data used to train the SAE and run CFS.

Outputs
-------
region_predictions.csv
    Frozen CFS region scores and candidate-region calls.
nucleotide_evidence.csv.gz
    One row per localized nucleotide, retaining ALL selected features active
    at that nucleotide (there is no one-feature-per-token truncation).
feature_hits.csv.gz
    Long-form rows for every active (nucleotide, selected-feature) pair.
candidate_intervals.csv
    Adjacent localized nucleotides merged into candidate-evidence intervals.
inference_summary.json
    Full provenance, frozen thresholds, counts, and scientific limitations.

Scientific scope
----------------
The CFS classifier was trained to distinguish natural plastid 5' intergenic
regions from dinucleotide-shuffled controls.  A positive region is therefore
"natural-intergenic-like", and an active selected feature localizes evidence
supporting that call.  Neither value is a calibrated probability of a CRE, and
the nucleotide intervals are candidate evidence rather than validated CRE
boundaries.  Independent Arabidopsis annotations provide the validation.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, TextIO

try:
    import h5py
    import numpy as np
    import torch
except ImportError as exc:  # pragma: no cover - dependency error is user-facing
    raise SystemExit(
        "Missing dependency: "
        f"{exc.name}. Activate the same environment used for CFS (torch, h5py, numpy)."
    ) from exc

try:
    # Reuse the exact encoder and buffering implementation used by CFS.  This
    # prevents inference from drifting in b_dec folding, thresholding, or dtype.
    from cfs_batchtopk import (
        as_python,
        encode_numpy_buffer,
        iter_buffered_regions,
        load_encoder,
        log,
    )
except ImportError as exc:  # pragma: no cover - location error is user-facing
    raise SystemExit(
        "Cannot import cfs_batchtopk.py. Keep this script in the same directory "
        "as the CFS script, or add that directory to PYTHONPATH."
    ) from exc


SUPPORTED_REGION_SCORES = {
    "cfs_mean_activation",
    "cfs_max_activation",
    "cfs_any_active_fraction",
    "cfs_sum_activation",
}

REGION_DERIVED_FIELDS = [
    "inference_n_tokens",
    "cfs_mean_activation",
    "cfs_max_activation",
    "cfs_any_active_fraction",
    "cfs_sum_activation",
    "cfs_selected_score_name",
    "cfs_selected_score",
    "cfs_region_threshold",
    "predicted_cfs_candidate_region",
    "localized_candidate_nucleotides",
    "localized_feature_hits",
    "candidate_intervals",
    "coordinate_status",
]

TOKEN_CONTEXT_FIELDS = [
    "inference_n_tokens",
    "cfs_selected_score_name",
    "cfs_selected_score",
    "cfs_region_threshold",
    "predicted_cfs_candidate_region",
]

NUCLEOTIDE_DERIVED_FIELDS = TOKEN_CONTEXT_FIELDS + [
    "local_token_offset_0based",
    "genome_position_0based",
    "coordinate_status",
    "n_active_selected_features",
    "max_feature_id",
    "max_feature_activation",
    "sum_selected_feature_activation",
    "active_feature_ids",
    "active_feature_activations",
]

FEATURE_HIT_DERIVED_FIELDS = TOKEN_CONTEXT_FIELDS + [
    "local_token_offset_0based",
    "genome_position_0based",
    "coordinate_status",
    "feature_id",
    "cfs_selection_rank",
    "activation",
]

INTERVAL_DERIVED_FIELDS = TOKEN_CONTEXT_FIELDS + [
    "interval_index_1based",
    "local_start_0based",
    "local_end_0based_exclusive",
    "local_span_nt",
    "supporting_nucleotides",
    "support_density",
    "genome_start_0based",
    "genome_end_0based_exclusive",
    "coordinate_status",
    "max_feature_activation",
    "sum_selected_feature_activation",
    "max_active_features_at_one_nucleotide",
    "active_feature_ids",
]

OUTPUT_FILENAMES = {
    "regions": "region_predictions.csv",
    "nucleotides": "nucleotide_evidence.csv.gz",
    "features": "feature_hits.csv.gz",
    "intervals": "candidate_intervals.csv",
    "summary": "inference_summary.json",
}


@dataclass(frozen=True)
class CFSSpec:
    selected_feature_ids: np.ndarray
    selected_score_name: str
    region_threshold: float
    sae_threshold: float
    reverse_complemented_h5: bool
    raw: dict[str, Any]


@dataclass(frozen=True)
class CoordinateContext:
    """Map sequence-local offsets back to zero-based genomic positions."""

    status: str
    reverse: bool
    circular: bool
    row_start: int | None
    row_end: int | None
    genome_length: int | None

    def position(self, offset: int) -> int | None:
        if self.status != "mapped":
            return None
        if self.reverse:
            assert self.row_end is not None
            position = self.row_end - 1 - offset
        else:
            assert self.row_start is not None
            position = self.row_start + offset
        if self.circular:
            assert self.genome_length is not None
            position %= self.genome_length
        return position

    def interval_coordinates(self, first_offset: int, last_offset: int) -> tuple[Any, Any, str]:
        if self.status != "mapped":
            return "", "", self.status
        first = self.position(first_offset)
        last = self.position(last_offset)
        assert first is not None and last is not None
        expected_span = last_offset - first_offset
        if self.circular and abs(first - last) != expected_span:
            # A BED-like start/end pair cannot faithfully represent an interval
            # crossing the circular origin.  Per-nucleotide modulo coordinates
            # remain available in nucleotide_evidence.csv.gz.
            return "", "", "crosses_circular_origin"
        return min(first, last), max(first, last) + 1, "mapped"


@dataclass
class IntervalAccumulator:
    first_offset: int
    last_offset: int
    supporting_nucleotides: int
    max_activation: float
    activation_sum: float
    max_active_features: int
    feature_ids: set[int]

    @classmethod
    def start(
        cls,
        offset: int,
        max_activation: float,
        activation_sum: float,
        n_active: int,
        feature_ids: Sequence[int],
    ) -> "IntervalAccumulator":
        return cls(
            first_offset=offset,
            last_offset=offset,
            supporting_nucleotides=1,
            max_activation=max_activation,
            activation_sum=activation_sum,
            max_active_features=n_active,
            feature_ids=set(map(int, feature_ids)),
        )

    def extend(
        self,
        offset: int,
        max_activation: float,
        activation_sum: float,
        n_active: int,
        feature_ids: Sequence[int],
    ) -> None:
        self.last_offset = offset
        self.supporting_nucleotides += 1
        self.max_activation = max(self.max_activation, max_activation)
        self.activation_sum += activation_sum
        self.max_active_features = max(self.max_active_features, n_active)
        self.feature_ids.update(map(int, feature_ids))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply a frozen SAE+CFS predictor to nucleotide-resolution Arabidopsis "
            "Evo2 embeddings and localize candidate evidence."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--h5", type=Path, required=True, help="Arabidopsis HDF5; each key is [nucleotides, d_in].")
    parser.add_argument("--index", type=Path, required=True, help="CSV with a unique h5_key row for each matrix.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="The exact SAE checkpoint used for CFS.")
    parser.add_argument("--cfs-summary", type=Path, required=True, help="Frozen CFS cfs_summary.json (ratio is recommended).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for inference outputs.")
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="COLUMN=VALUE",
        help="Optional exact index-row filter; repeat for multiple conditions (for example --filter label=1).",
    )
    parser.add_argument("--batch-size", type=int, default=8192, help="Tokens per SAE encoder forward.")
    parser.add_argument(
        "--read-buffer-tokens",
        type=int,
        default=16384,
        help="Approximate number of HDF5 tokens concatenated before encoding.",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:N, or cpu.")
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16", "auto"),
        default="float32",
        help="Use float32 to reproduce the existing CFS run most closely.",
    )
    parser.add_argument("--allow-tf32", action="store_true", help="Allow faster but slightly less reproducible CUDA TF32.")
    parser.add_argument(
        "--token-min-activation",
        type=float,
        default=None,
        help=(
            "Threshold for localization output only. It must be >= the frozen SAE threshold; "
            "the region classifier always uses the original SAE threshold."
        ),
    )
    parser.add_argument(
        "--min-active-features",
        type=int,
        default=1,
        help="Require at least this many selected features at a nucleotide before localizing it.",
    )
    parser.add_argument(
        "--hit-scope",
        choices=("predicted-regions", "all-regions"),
        default="predicted-regions",
        help="Localize evidence only in positive candidate regions, or in every input region.",
    )
    parser.add_argument(
        "--merge-gap",
        type=int,
        default=0,
        help="Merge localized nucleotides separated by at most this many unsupported nucleotides.",
    )
    parser.add_argument(
        "--write-feature-hits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write every active (nucleotide, selected-feature) pair; never truncates to one hit per token.",
    )
    parser.add_argument(
        "--allow-length-mismatch",
        action="store_true",
        help="Allow HDF5 token count to differ from index region_len. Coordinates may then be unsafe.",
    )
    parser.add_argument(
        "--require-genome-coordinates",
        action="store_true",
        help="Fail unless every row can be mapped safely to genomic coordinates.",
    )
    parser.add_argument(
        "--confirm-compatible-embeddings",
        action="store_true",
        help=(
            "Required acknowledgement that the HDF5 used the same Evo2 checkpoint, layer 26 "
            "residual-stream location, nucleotide slicing, and orientation as SAE/CFS."
        ),
    )
    parser.add_argument(
        "--embedding-model-id",
        default="evo2_7b_262k",
        help="Provenance label only; the script cannot infer the model from an HDF5 matrix.",
    )
    parser.add_argument(
        "--embedding-layer-id",
        default="blocks.26 residual stream",
        help="Provenance label only; the script cannot infer the layer from an HDF5 matrix.",
    )
    parser.add_argument("--progress-every-regions", type=int, default=1000, help="Progress reporting cadence.")
    parser.add_argument(
        "--hash-large-inputs",
        action="store_true",
        help="Also SHA256 the checkpoint and HDF5. This is rigorous but may read several GB.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace only this script's named output files.")
    return parser.parse_args()


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} does not exist or is not a file: {path}")


def finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


def parse_bool(value: Any, field: str, h5_key: str) -> bool:
    text = str(value if value is not None else "").strip().lower()
    if text in {"", "0", "false", "f", "no", "n"}:
        return False
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    raise ValueError(f"Index field {field!r} for {h5_key!r} is not boolean: {value!r}")


def optional_int(value: Any, field: str, h5_key: str) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Index field {field!r} for {h5_key!r} is not an integer: {value!r}") from exc


def load_cfs_spec(path: Path) -> CFSSpec:
    require_file(path, "CFS summary")
    with path.open() as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError("CFS summary must contain a JSON object.")

    feature_values = raw.get("selected_feature_ids")
    if not isinstance(feature_values, list) or not feature_values:
        raise ValueError("CFS summary has no non-empty selected_feature_ids list.")
    try:
        feature_ids = np.asarray([int(value) for value in feature_values], dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError("CFS selected_feature_ids must all be integers.") from exc
    if len(np.unique(feature_ids)) != len(feature_ids):
        raise ValueError("CFS selected_feature_ids contains duplicates.")

    score_name = str(raw.get("chosen_region_score", ""))
    if score_name not in SUPPORTED_REGION_SCORES:
        raise ValueError(
            f"Unsupported chosen_region_score={score_name!r}; expected one of {sorted(SUPPORTED_REGION_SCORES)}."
        )
    operating_point = raw.get("selection_operating_point")
    if not isinstance(operating_point, dict):
        raise ValueError("CFS summary lacks selection_operating_point.")
    region_threshold = finite_float(operating_point.get("threshold"), "selection region threshold")

    checkpoint = raw.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("CFS summary lacks checkpoint metadata.")
    sae_threshold = finite_float(checkpoint.get("used_inference_threshold"), "SAE inference threshold")
    if sae_threshold < 0:
        raise ValueError("SAE inference threshold cannot be negative.")

    arguments = raw.get("arguments")
    if not isinstance(arguments, dict) or "reverse_complemented_h5" not in arguments:
        raise ValueError(
            "CFS summary does not record arguments.reverse_complemented_h5; "
            "the nucleotide coordinate/orientation convention is ambiguous."
        )
    reverse_value = arguments["reverse_complemented_h5"]
    if not isinstance(reverse_value, bool):
        raise ValueError(
            "CFS arguments.reverse_complemented_h5 must be a JSON boolean, "
            f"got {reverse_value!r}."
        )
    reverse_complemented_h5 = reverse_value

    return CFSSpec(
        selected_feature_ids=feature_ids,
        selected_score_name=score_name,
        region_threshold=region_threshold,
        sae_threshold=sae_threshold,
        reverse_complemented_h5=reverse_complemented_h5,
        raw=raw,
    )


def compare_checkpoint_to_cfs(
    spec: CFSSpec,
    encoder: Any,
    actual: dict[str, Any],
) -> None:
    """Reject a checkpoint that cannot be shown to match the CFS run."""

    expected = spec.raw["checkpoint"]
    mismatches: list[str] = []

    scalar_fields = [
        "encoder_d_in",
        "encoder_d_sae",
        "checkpoint_epoch",
        "checkpoint_global_step",
        "checkpoint_tokens_seen",
        "b_dec_folded_into_encoder_bias",
    ]
    for field in scalar_fields:
        expected_value = expected.get(field)
        actual_value = actual.get(field)
        if expected_value is not None and actual_value != expected_value:
            mismatches.append(f"{field}: CFS={expected_value!r}, checkpoint={actual_value!r}")

    expected_config = expected.get("model_config")
    actual_config = actual.get("model_config")
    if isinstance(expected_config, dict):
        if not isinstance(actual_config, dict):
            mismatches.append("model_config is missing from checkpoint")
        else:
            for key, expected_value in expected_config.items():
                if key not in actual_config or actual_config[key] != expected_value:
                    mismatches.append(
                        f"model_config.{key}: CFS={expected_value!r}, checkpoint={actual_config.get(key)!r}"
                    )

    expected_original_threshold = expected.get("checkpoint_cfs_inference", {}).get("threshold")
    actual_original_threshold = actual.get("checkpoint_cfs_inference", {}).get("threshold")
    if expected_original_threshold is not None:
        if actual_original_threshold is None or not math.isclose(
            float(actual_original_threshold),
            float(expected_original_threshold),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            mismatches.append(
                "checkpoint's learned threshold: "
                f"CFS={expected_original_threshold!r}, checkpoint={actual_original_threshold!r}"
            )

    if not math.isclose(float(encoder.threshold), spec.sae_threshold, rel_tol=1e-9, abs_tol=1e-9):
        mismatches.append(
            f"used SAE threshold: CFS={spec.sae_threshold!r}, inference={encoder.threshold!r}"
        )
    if np.any(spec.selected_feature_ids < 0) or np.any(spec.selected_feature_ids >= encoder.d_sae):
        mismatches.append(
            f"selected feature IDs fall outside checkpoint dictionary [0, {encoder.d_sae})"
        )

    if mismatches:
        details = "\n  - ".join(mismatches)
        raise ValueError(
            "The SAE checkpoint is not demonstrably compatible with the supplied CFS summary:\n"
            f"  - {details}\n"
            "Use the exact checkpoint that generated this CFS result."
        )


def parse_filters(raw_filters: Sequence[str]) -> list[tuple[str, str]]:
    filters: list[tuple[str, str]] = []
    for item in raw_filters:
        if "=" not in item:
            raise ValueError(f"Invalid --filter {item!r}; expected COLUMN=VALUE.")
        column, value = item.split("=", 1)
        column = column.strip()
        if not column:
            raise ValueError(f"Invalid --filter {item!r}; column is empty.")
        filters.append((column, value))
    return filters


def read_index(path: Path, filters: Sequence[tuple[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    require_file(path, "Index CSV")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Index CSV has no header.")
        fieldnames = list(reader.fieldnames)
        if "h5_key" not in fieldnames:
            raise ValueError("Index CSV is missing required column 'h5_key'.")
        missing_filter_columns = sorted({column for column, _ in filters}.difference(fieldnames))
        if missing_filter_columns:
            raise ValueError(f"Index CSV lacks filter columns: {missing_filter_columns}")
        rows = [
            row
            for row in reader
            if all(row.get(column, "") == expected for column, expected in filters)
        ]
    if not rows:
        raise ValueError("No index rows remain after applying filters.")
    keys = [row["h5_key"] for row in rows]
    if any(not key for key in keys):
        raise ValueError("Index CSV contains a blank h5_key.")
    if len(set(keys)) != len(keys):
        raise ValueError("Index CSV contains duplicate h5_key values.")
    return rows, fieldnames


def check_output_field_collisions(index_fields: Sequence[str]) -> None:
    derived = set(
        REGION_DERIVED_FIELDS
        + NUCLEOTIDE_DERIVED_FIELDS
        + FEATURE_HIT_DERIVED_FIELDS
        + INTERVAL_DERIVED_FIELDS
    )
    collisions = sorted(set(index_fields).intersection(derived))
    if collisions:
        raise ValueError(
            "Index columns collide with inference output columns: "
            f"{collisions}. Rename those input columns to preserve unambiguous provenance."
        )


def coordinate_context(
    row: dict[str, str],
    n_tokens: int,
    reverse_complemented_h5: bool,
) -> CoordinateContext:
    key = row["h5_key"]
    is_rev = parse_bool(row.get("is_rev"), "is_rev", key)
    is_wrap = parse_bool(row.get("is_wrap"), "is_wrap", key)
    reverse = reverse_complemented_h5 and is_rev
    row_start = optional_int(row.get("row_start"), "row_start", key)
    row_end = optional_int(row.get("row_end"), "row_end", key)
    genome_length = optional_int(row.get("genome_length"), "genome_length", key)

    if genome_length is not None and genome_length <= 0:
        raise ValueError(f"genome_length for {key!r} must be positive.")
    if is_wrap and genome_length is None:
        return CoordinateContext(
            "wrap_without_genome_length", reverse, True, row_start, row_end, None
        )
    if reverse and row_end is None:
        return CoordinateContext(
            "missing_row_end_for_reverse", reverse, is_wrap, row_start, row_end, genome_length
        )
    if not reverse and row_start is None:
        return CoordinateContext(
            "missing_row_start", reverse, is_wrap, row_start, row_end, genome_length
        )
    if not is_wrap and row_start is not None and row_end is not None:
        if row_end < row_start:
            return CoordinateContext(
                "invalid_coordinate_order", reverse, False, row_start, row_end, genome_length
            )
        if row_end - row_start != n_tokens:
            return CoordinateContext(
                "coordinate_span_length_mismatch",
                reverse,
                False,
                row_start,
                row_end,
                genome_length,
            )
    return CoordinateContext("mapped", reverse, is_wrap, row_start, row_end, genome_length)


def preflight_h5(
    path: Path,
    rows: Sequence[dict[str, str]],
    d_in: int,
    reverse_complemented_h5: bool,
    allow_length_mismatch: bool,
    require_genome_coordinates: bool,
) -> tuple[int, dict[str, int], dict[str, str]]:
    """Validate every indexed HDF5 dataset before creating any output."""

    require_file(path, "HDF5")
    total_tokens = 0
    lengths: dict[str, int] = {}
    coordinate_statuses: dict[str, str] = {}
    with h5py.File(path, "r") as h5:
        for row in rows:
            key = row["h5_key"]
            if key not in h5:
                raise KeyError(f"Index key is absent from HDF5: {key!r}")
            dataset = h5[key]
            if not isinstance(dataset, h5py.Dataset):
                raise TypeError(f"HDF5 key {key!r} is not a dataset.")
            shape = tuple(dataset.shape)
            if len(shape) != 2 or int(shape[1]) != d_in:
                raise ValueError(f"HDF5 key {key!r} has shape {shape}; expected [nucleotides, {d_in}].")
            n_tokens = int(shape[0])
            if n_tokens <= 0:
                raise ValueError(f"HDF5 key {key!r} contains zero tokens.")
            if row.get("hidden_dim", "") not in {"", str(d_in)}:
                raise ValueError(
                    f"Index hidden_dim={row.get('hidden_dim')!r} for {key!r}; checkpoint d_in={d_in}."
                )
            expected_length = optional_int(row.get("region_len"), "region_len", key)
            if expected_length is not None and expected_length != n_tokens and not allow_length_mismatch:
                raise ValueError(
                    f"Length mismatch for {key!r}: HDF5 has {n_tokens} tokens but index region_len="
                    f"{expected_length}. At nucleotide resolution these must match. Correct the extraction, "
                    "or use --allow-length-mismatch only after proving why the difference is safe."
                )
            context = coordinate_context(row, n_tokens, reverse_complemented_h5)
            coordinate_statuses[key] = context.status
            if require_genome_coordinates and context.status != "mapped":
                raise ValueError(
                    f"Cannot map {key!r} to safe genome coordinates: {context.status}. "
                    "Correct the index or omit --require-genome-coordinates and use local offsets."
                )
            lengths[key] = n_tokens
            total_tokens += n_tokens
    return total_tokens, lengths, coordinate_statuses


def region_metrics(codes: np.ndarray) -> dict[str, float]:
    any_active = np.any(codes > 0, axis=1)
    return {
        "cfs_mean_activation": float(codes.mean()),
        "cfs_max_activation": float(codes.max()),
        "cfs_any_active_fraction": float(any_active.mean()),
        "cfs_sum_activation": float(codes.sum()),
    }


def context_fields(
    n_tokens: int,
    spec: CFSSpec,
    selected_score: float,
    predicted: bool,
) -> dict[str, Any]:
    return {
        "inference_n_tokens": n_tokens,
        "cfs_selected_score_name": spec.selected_score_name,
        "cfs_selected_score": selected_score,
        "cfs_region_threshold": spec.region_threshold,
        "predicted_cfs_candidate_region": int(predicted),
    }


def interval_output_row(
    row: dict[str, str],
    common: dict[str, Any],
    interval: IntervalAccumulator,
    interval_index: int,
    coordinates: CoordinateContext,
) -> dict[str, Any]:
    span = interval.last_offset - interval.first_offset + 1
    genome_start, genome_end, coordinate_status = coordinates.interval_coordinates(
        interval.first_offset, interval.last_offset
    )
    return {
        **row,
        **common,
        "interval_index_1based": interval_index,
        "local_start_0based": interval.first_offset,
        "local_end_0based_exclusive": interval.last_offset + 1,
        "local_span_nt": span,
        "supporting_nucleotides": interval.supporting_nucleotides,
        "support_density": interval.supporting_nucleotides / span,
        "genome_start_0based": genome_start,
        "genome_end_0based_exclusive": genome_end,
        "coordinate_status": coordinate_status,
        "max_feature_activation": interval.max_activation,
        "sum_selected_feature_activation": interval.activation_sum,
        "max_active_features_at_one_nucleotide": interval.max_active_features,
        "active_feature_ids": ";".join(map(str, sorted(interval.feature_ids))),
    }


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_provenance(path: Path, include_hash: bool) -> dict[str, Any]:
    stat = path.stat()
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_utc": dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc).isoformat(),
    }
    if include_hash:
        result["sha256"] = sha256_file(path)
    return result


def prepare_output_paths(output_dir: Path, overwrite: bool) -> tuple[dict[str, Path], dict[str, Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    final_paths = {name: output_dir / filename for name, filename in OUTPUT_FILENAMES.items()}
    temporary_paths = {
        name: path.with_name(f".{path.name}.tmp")
        for name, path in final_paths.items()
    }
    existing = [path for path in final_paths.values() if path.exists()]
    if existing and not overwrite:
        joined = "\n  - ".join(map(str, existing))
        raise FileExistsError(
            "Refusing to overwrite existing inference outputs:\n"
            f"  - {joined}\n"
            "Choose a fresh --output-dir or pass --overwrite."
        )
    for path in temporary_paths.values():
        if path.exists():
            if overwrite:
                path.unlink()
            else:
                raise FileExistsError(
                    f"Stale temporary output exists: {path}. Inspect it or rerun with --overwrite."
                )
    return final_paths, temporary_paths


def open_csv_writer(path: Path, fieldnames: Sequence[str], compressed: bool) -> tuple[TextIO, csv.DictWriter]:
    if compressed:
        handle = gzip.open(path, "wt", newline="")
    else:
        handle = path.open("w", newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
    writer.writeheader()
    return handle, writer


def cleanup_temporaries(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def main() -> None:
    args = parse_args()
    if not args.confirm_compatible_embeddings:
        raise ValueError(
            "--confirm-compatible-embeddings is required. Before setting it, verify that Arabidopsis "
            "embeddings use the same Evo2 checkpoint, layer-26 residual-stream hook, nucleotide slicing, "
            "and orientation convention as the SAE/CFS data."
        )
    if args.batch_size <= 0 or args.read_buffer_tokens <= 0:
        raise ValueError("--batch-size and --read-buffer-tokens must be positive.")
    if args.min_active_features <= 0:
        raise ValueError("--min-active-features must be positive.")
    if args.merge_gap < 0:
        raise ValueError("--merge-gap cannot be negative.")
    if args.progress_every_regions <= 0:
        raise ValueError("--progress-every-regions must be positive.")
    for path, description in (
        (args.h5, "HDF5"),
        (args.index, "Index CSV"),
        (args.checkpoint, "SAE checkpoint"),
        (args.cfs_summary, "CFS summary"),
    ):
        require_file(path, description)

    spec = load_cfs_spec(args.cfs_summary)
    if args.min_active_features > len(spec.selected_feature_ids):
        raise ValueError(
            f"--min-active-features={args.min_active_features} exceeds the "
            f"{len(spec.selected_feature_ids)} selected CFS features."
        )
    token_min_activation = (
        spec.sae_threshold
        if args.token_min_activation is None
        else finite_float(args.token_min_activation, "token localization threshold")
    )
    if token_min_activation < spec.sae_threshold:
        raise ValueError(
            f"--token-min-activation={token_min_activation} is below the frozen SAE threshold "
            f"{spec.sae_threshold}. Below-threshold codes were zero in CFS and cannot be introduced now."
        )

    encoder_args = argparse.Namespace(
        checkpoint=args.checkpoint,
        inference_threshold=spec.sae_threshold,
        device=args.device,
        dtype=args.dtype,
        allow_tf32=args.allow_tf32,
    )
    encoder, checkpoint_metadata = load_encoder(encoder_args)
    compare_checkpoint_to_cfs(spec, encoder, checkpoint_metadata)

    filters = parse_filters(args.filter)
    rows, index_fields = read_index(args.index, filters)
    check_output_field_collisions(index_fields)
    total_tokens, lengths, preflight_coordinate_statuses = preflight_h5(
        args.h5,
        rows,
        encoder.d_in,
        spec.reverse_complemented_h5,
        args.allow_length_mismatch,
        args.require_genome_coordinates,
    )
    log(
        f"Preflight passed: {len(rows):,} regions, {total_tokens:,} nucleotide-resolution "
        f"activations, d_in={encoder.d_in}."
    )
    log(
        f"Frozen CFS: mode={spec.raw.get('cfs_score_mode')}, "
        f"{len(spec.selected_feature_ids)} features, region score={spec.selected_score_name}, "
        f"region threshold={spec.region_threshold:.9g}, SAE threshold={spec.sae_threshold:.9g}."
    )

    final_paths, temporary_paths = prepare_output_paths(args.output_dir, args.overwrite)
    if not args.write_feature_hits and final_paths["features"].exists():
        # With --overwrite, remove an older optional long-form file so it
        # cannot be mistaken for an output of the current run.
        final_paths["features"].unlink()
        log(f"Removed stale optional output: {final_paths['features']}")
    handles: list[TextIO] = []
    counts: dict[str, int] = {
        "regions": 0,
        "tokens": 0,
        "predicted_candidate_regions": 0,
        "localized_candidate_nucleotides": 0,
        "localized_feature_hits": 0,
        "candidate_intervals": 0,
        "regions_with_localized_evidence_but_unmapped_coordinates": 0,
    }

    try:
        region_handle, region_writer = open_csv_writer(
            temporary_paths["regions"], index_fields + REGION_DERIVED_FIELDS, compressed=False
        )
        nucleotide_handle, nucleotide_writer = open_csv_writer(
            temporary_paths["nucleotides"],
            index_fields + NUCLEOTIDE_DERIVED_FIELDS,
            compressed=True,
        )
        interval_handle, interval_writer = open_csv_writer(
            temporary_paths["intervals"], index_fields + INTERVAL_DERIVED_FIELDS, compressed=False
        )
        handles.extend([region_handle, nucleotide_handle, interval_handle])

        feature_handle: TextIO | None = None
        feature_writer: csv.DictWriter | None = None
        if args.write_feature_hits:
            feature_handle, feature_writer = open_csv_writer(
                temporary_paths["features"],
                index_fields + FEATURE_HIT_DERIVED_FIELDS,
                compressed=True,
            )
            handles.append(feature_handle)

        feature_rank = {
            int(feature_id): rank
            for rank, feature_id in enumerate(spec.selected_feature_ids.tolist(), start=1)
        }

        completed = 0
        with h5py.File(args.h5, "r") as h5:
            for matrix, buffered_regions in iter_buffered_regions(
                h5,
                rows,
                encoder.d_in,
                args.read_buffer_tokens,
            ):
                selected_codes = np.empty(
                    (matrix.shape[0], len(spec.selected_feature_ids)),
                    dtype=np.float32,
                )
                for start, end, codes in encode_numpy_buffer(encoder, matrix, args.batch_size):
                    selected = codes[:, spec.selected_feature_ids]
                    selected_codes[start:end] = selected.float().cpu().numpy()
                    del selected

                for row, start, end in buffered_regions:
                    region_codes = selected_codes[start:end]
                    n_tokens = int(end - start)
                    if n_tokens != lengths[row["h5_key"]]:
                        raise RuntimeError("Internal buffering changed a preflight-validated region length.")
                    metrics = region_metrics(region_codes)
                    selected_score = metrics[spec.selected_score_name]
                    predicted = selected_score >= spec.region_threshold
                    if predicted:
                        counts["predicted_candidate_regions"] += 1
                    common = context_fields(n_tokens, spec, selected_score, predicted)
                    coordinates = coordinate_context(
                        row,
                        n_tokens,
                        spec.reverse_complemented_h5,
                    )

                    localize_region = predicted or args.hit_scope == "all-regions"
                    region_nucleotides = 0
                    region_feature_hits = 0
                    region_intervals = 0
                    current_interval: IntervalAccumulator | None = None

                    if localize_region:
                        for offset, values in enumerate(region_codes):
                            active_local = np.flatnonzero(values >= token_min_activation)
                            if active_local.size < args.min_active_features:
                                continue
                            order = np.argsort(-values[active_local], kind="stable")
                            active_local = active_local[order]
                            feature_ids = spec.selected_feature_ids[active_local]
                            activations = values[active_local].astype(np.float64, copy=False)
                            n_active = int(active_local.size)
                            max_activation = float(activations[0])
                            activation_sum = float(activations.sum())
                            genome_position = coordinates.position(offset)

                            nucleotide_writer.writerow(
                                {
                                    **row,
                                    **common,
                                    "local_token_offset_0based": offset,
                                    "genome_position_0based": "" if genome_position is None else genome_position,
                                    "coordinate_status": coordinates.status,
                                    "n_active_selected_features": n_active,
                                    "max_feature_id": int(feature_ids[0]),
                                    "max_feature_activation": max_activation,
                                    "sum_selected_feature_activation": activation_sum,
                                    "active_feature_ids": ";".join(map(str, feature_ids.tolist())),
                                    "active_feature_activations": ";".join(
                                        format(float(value), ".9g") for value in activations
                                    ),
                                }
                            )
                            region_nucleotides += 1
                            region_feature_hits += n_active

                            if feature_writer is not None:
                                for feature_id, activation in zip(feature_ids.tolist(), activations):
                                    feature_writer.writerow(
                                        {
                                            **row,
                                            **common,
                                            "local_token_offset_0based": offset,
                                            "genome_position_0based": (
                                                "" if genome_position is None else genome_position
                                            ),
                                            "coordinate_status": coordinates.status,
                                            "feature_id": int(feature_id),
                                            "cfs_selection_rank": feature_rank[int(feature_id)],
                                            "activation": float(activation),
                                        }
                                    )

                            if current_interval is None:
                                current_interval = IntervalAccumulator.start(
                                    offset,
                                    max_activation,
                                    activation_sum,
                                    n_active,
                                    feature_ids.tolist(),
                                )
                            elif offset - current_interval.last_offset <= args.merge_gap + 1:
                                current_interval.extend(
                                    offset,
                                    max_activation,
                                    activation_sum,
                                    n_active,
                                    feature_ids.tolist(),
                                )
                            else:
                                region_intervals += 1
                                interval_writer.writerow(
                                    interval_output_row(
                                        row,
                                        common,
                                        current_interval,
                                        region_intervals,
                                        coordinates,
                                    )
                                )
                                current_interval = IntervalAccumulator.start(
                                    offset,
                                    max_activation,
                                    activation_sum,
                                    n_active,
                                    feature_ids.tolist(),
                                )

                        if current_interval is not None:
                            region_intervals += 1
                            interval_writer.writerow(
                                interval_output_row(
                                    row,
                                    common,
                                    current_interval,
                                    region_intervals,
                                    coordinates,
                                )
                            )

                    if region_nucleotides and coordinates.status != "mapped":
                        counts["regions_with_localized_evidence_but_unmapped_coordinates"] += 1
                    region_writer.writerow(
                        {
                            **row,
                            "inference_n_tokens": n_tokens,
                            **metrics,
                            "cfs_selected_score_name": spec.selected_score_name,
                            "cfs_selected_score": selected_score,
                            "cfs_region_threshold": spec.region_threshold,
                            "predicted_cfs_candidate_region": int(predicted),
                            "localized_candidate_nucleotides": region_nucleotides,
                            "localized_feature_hits": region_feature_hits,
                            "candidate_intervals": region_intervals,
                            "coordinate_status": coordinates.status,
                        }
                    )
                    counts["regions"] += 1
                    counts["tokens"] += n_tokens
                    counts["localized_candidate_nucleotides"] += region_nucleotides
                    counts["localized_feature_hits"] += region_feature_hits
                    counts["candidate_intervals"] += region_intervals
                    completed += 1
                    if completed % args.progress_every_regions == 0:
                        log(f"Processed {completed:,}/{len(rows):,} regions.")
                del selected_codes

        for handle in handles:
            handle.close()
        handles.clear()

        if not args.write_feature_hits:
            # No feature file was opened.  Do not leave a stale temporary from
            # an interrupted/overwritten run, and omit it from committed outputs.
            temporary_paths["features"].unlink(missing_ok=True)

        input_provenance = {
            "index": file_provenance(args.index, include_hash=True),
            "cfs_summary": file_provenance(args.cfs_summary, include_hash=True),
            "checkpoint": file_provenance(args.checkpoint, include_hash=args.hash_large_inputs),
            "h5": file_provenance(args.h5, include_hash=args.hash_large_inputs),
        }
        status_counts: dict[str, int] = {}
        for status in preflight_coordinate_statuses.values():
            status_counts[status] = status_counts.get(status, 0) + 1

        summary = {
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "purpose": "Frozen SAE+CFS inference and candidate-nucleotide localization on Arabidopsis",
            "scientific_scope": (
                "Calls indicate similarity to natural plastid 5' intergenic sequence versus "
                "dinucleotide-shuffled controls. They are candidate CRE evidence, not calibrated "
                "CRE probabilities or validated nucleotide boundaries."
            ),
            "embedding_compatibility_acknowledged": True,
            "embedding_provenance_labels": {
                "model_id": args.embedding_model_id,
                "layer_id": args.embedding_layer_id,
                "required_orientation_matches_cfs_reverse_complemented_h5": (
                    spec.reverse_complemented_h5
                ),
            },
            "inputs": input_provenance,
            "filters": [{"column": column, "value": value} for column, value in filters],
            "frozen_cfs": {
                "cfs_score_mode": spec.raw.get("cfs_score_mode"),
                "selected_feature_ids": spec.selected_feature_ids.tolist(),
                "chosen_region_score": spec.selected_score_name,
                "region_threshold_from_selection_set": spec.region_threshold,
                "sae_inference_threshold": spec.sae_threshold,
                "reference_selection_metrics": spec.raw.get("selection_region_metrics"),
                "reference_evaluation_metrics": spec.raw.get("evaluation_region_metrics"),
                "reference_evaluation_operating_metrics": spec.raw.get(
                    "evaluation_operating_metrics"
                ),
            },
            "checkpoint": checkpoint_metadata,
            "localization": {
                "token_min_activation": token_min_activation,
                "min_active_features": args.min_active_features,
                "hit_scope": args.hit_scope,
                "merge_gap": args.merge_gap,
                "write_all_feature_hits": args.write_feature_hits,
                "one_feature_per_token_truncation": False,
            },
            "counts": {
                **counts,
                "candidate_region_fraction": (
                    counts["predicted_candidate_regions"] / max(counts["regions"], 1)
                ),
                "preflight_coordinate_statuses": status_counts,
            },
            "outputs": {
                name: str(path.resolve())
                for name, path in final_paths.items()
                if name != "features" or args.write_feature_hits
            },
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "h5py": h5py.__version__,
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "device": str(encoder.device),
                "dtype": str(encoder.dtype).replace("torch.", ""),
                "allow_tf32": args.allow_tf32,
            },
            "interpretation_warnings": [
                "Arabidopsis labels were not used to select features or tune thresholds.",
                "predicted_cfs_candidate_region is a natural-versus-shuffled intergenic call, not a CRE probability.",
                "Nucleotide evidence is defined by firing of frozen selected SAE features; it is not a supervised CRE boundary.",
                "Use independent Arabidopsis annotations or experiments for validation.",
                "Rows without safe genome coordinates retain sequence-local zero-based offsets.",
            ],
        }
        with temporary_paths["summary"].open("w") as handle:
            json.dump(as_python(summary), handle, indent=2, sort_keys=True)
            handle.write("\n")

        commit_names = ["regions", "nucleotides", "intervals"]
        if args.write_feature_hits:
            commit_names.append("features")
        # Commit the summary last so it is never the marker of a run whose
        # data files have not all been moved into place.
        commit_names.append("summary")
        for name in commit_names:
            os.replace(temporary_paths[name], final_paths[name])

    except Exception:
        for handle in handles:
            try:
                handle.close()
            except Exception:
                pass
        cleanup_temporaries(list(temporary_paths.values()))
        raise

    log(
        "Inference complete: "
        f"{counts['predicted_candidate_regions']:,}/{counts['regions']:,} candidate regions; "
        f"{counts['localized_candidate_nucleotides']:,} localized nucleotides; "
        f"{counts['candidate_intervals']:,} intervals."
    )
    log(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
