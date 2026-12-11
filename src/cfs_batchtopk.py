#!/usr/bin/env python3
"""Contrastive Feature Search (CFS) for a trained BatchTopK SAE.

This program deliberately does *not* load Evo 2.  It consumes the token-level
activation matrices already stored in an HDF5 file, applies the encoder of a
trained BatchTopK SAE, and performs the CFS comparison:

    mean(SAE codes | real 5' intergenic regions)
      - mean(SAE codes | dinucleotide-shuffled regions).

The checkpoint used in this project contains a learned fixed inference
threshold.  That threshold is used instead of BatchTopK at inference time,
because BatchTopK activations depend on which unrelated tokens happen to share
a batch.  The resulting codes are therefore suitable for genome scans.

The CFS split is further divided *by accession* into feature-discovery and
evaluation accessions.  Ranking on one set and reporting on the other avoids
the optimistic scores obtained when the same genomes select and evaluate a
feature.

Outputs
-------
* cfs_feature_ranking.csv       Selection-set CFS ranking of every SAE feature.
* cfs_feature_evaluation.csv    Token-level held-out metrics for selected features.
* cfs_region_predictions.csv    Held-out and selection region-level predictions.
* cfs_group_split.csv           Reproducible accession discovery/evaluation split.
* cfs_summary.json              Parameters, checkpoint metadata, and metrics.
* cfs_token_hits.csv.gz         Optional token locations for candidate features.

The biological labels available here are "real intergenic" versus
"dinucleotide shuffled intergenic".  Consequently, CFS identifies features
enriched in natural plastid 5' intergenic sequence; these are *candidate* cis
regulatory features, not experimentally validated CRE labels.  Validating
specific CREs requires independent annotated or experimental CRE data.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import math
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

try:
    import h5py
    import numpy as np
    import torch
except ImportError as exc:  # pragma: no cover - dependency error is user-facing
    raise SystemExit(
        "Missing dependency: "
        f"{exc.name}. Activate an environment with torch, h5py and numpy."
    ) from exc


REQUIRED_INDEX_COLUMNS = {"h5_key", "label", "split"}
EPSILON = 1e-12


def log(message: str) -> None:
    timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def as_python(value: Any) -> Any:
    """Convert NumPy/Torch scalars recursively so JSON never surprises us."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        return value.item()
    if isinstance(value, dict):
        return {str(k): as_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_python(v) for v in value]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Streaming CFS over existing HDF5 activations using a BatchTopK SAE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--h5", type=Path, required=True, help="HDF5 of [tokens, d_in] activation matrices.")
    parser.add_argument("--index", type=Path, required=True, help="CSV associating h5_key with labels and metadata.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="BatchTopK SAE .pt checkpoint.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory created for CFS results.")
    parser.add_argument(
        "--data-split",
        default="cfs",
        help="Value in the CSV split column to use. This should be held out from SAE training.",
    )
    parser.add_argument("--positive-label", default="1", help="CSV label denoting real (unshuffled) intergenic sequence.")
    parser.add_argument("--group-column", default="accession", help="CSV column used to keep genomes disjoint.")
    parser.add_argument(
        "--selection-fraction",
        type=float,
        default=0.5,
        help="Fraction of accession groups reserved for CFS feature discovery; the rest is evaluation-only.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the accession split.")
    parser.add_argument("--top-k", type=int, default=20, help="Number of real-sequence-enriched features retained after CFS.")
    parser.add_argument(
        "--min-active-tokens",
        type=int,
        default=25,
        help="Require a feature to be active this many times in the discovery set before ranking it.",
    )
    parser.add_argument(
        "--score",
        choices=("difference", "ratio"),
        default="difference",
        help=(
            "Feature ranking criterion. 'difference' ranks by mean(real)-mean(shuffled) activation "
            "(favours frequent, generic features). 'ratio' ranks by the log2 ratio of activation rates "
            "real/shuffled with a pseudo-count (favours specific detectors -- better for candidate CREs)."
        ),
    )
    parser.add_argument(
        "--ratio-pseudocount",
        type=float,
        default=1e-4,
        help="Additive smoothing on activation rates for --score ratio; damps rare features. Ignored for --score difference.",
    )
    parser.add_argument(
        "--inference-threshold",
        type=float,
        default=None,
        help="Override the learned fixed SAE inference threshold. Normally leave unset.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="Tokens per GPU encoder forward. Reduce if CUDA runs out of memory.",
    )
    parser.add_argument(
        "--read-buffer-tokens",
        type=int,
        default=16384,
        help="Number of tokens concatenated from HDF5 before GPU processing.",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:N, or cpu (CPU is much slower).")
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16", "auto"),
        default="float32",
        help="Encoder calculation dtype. float32 is most reproducible; bf16 is faster on A100/H100.",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="Allow TensorFloat-32 GEMMs on Ampere/Hopper. Faster but slightly less reproducible.",
    )
    parser.add_argument(
        "--write-token-hits",
        action="store_true",
        help="Write gzip-compressed local candidate positions for selected features in real sequences.",
    )
    parser.add_argument(
        "--max-hits-per-token",
        type=int,
        default=1,
        help="When writing hits, retain at most this many selected features per token.",
    )
    parser.add_argument(
        "--hit-min-activation",
        type=float,
        default=None,
        help="Additional minimum selected-feature activation for token hits; defaults to the SAE threshold.",
    )
    parser.add_argument(
        "--hits-all-labels",
        action="store_true",
        help="Also write hits from shuffled controls. Default writes only real sequences.",
    )
    parser.add_argument(
        "--reverse-complemented-h5",
        action="store_true",
        help=(
            "Use reverse genomic coordinates for rows where is_rev is true. Leave unset when matrices "
            "were sliced directly from forward-orientation full-genome Evo activations."
        ),
    )
    parser.add_argument("--progress-every-regions", type=int, default=1000, help="Progress-report cadence.")
    return parser.parse_args()


@dataclass
class FeatureSummary:
    tokens: int
    activation_sum: np.ndarray
    active_count: np.ndarray

    @classmethod
    def zeros(cls, n_features: int) -> "FeatureSummary":
        return cls(
            tokens=0,
            activation_sum=np.zeros(n_features, dtype=np.float64),
            active_count=np.zeros(n_features, dtype=np.int64),
        )

    def add_codes(self, codes: torch.Tensor) -> None:
        self.tokens += int(codes.shape[0])
        self.activation_sum += codes.sum(dim=0, dtype=torch.float64).cpu().numpy()
        self.active_count += (codes > 0).sum(dim=0, dtype=torch.int64).cpu().numpy()

    def add_selected_codes(self, codes: np.ndarray) -> None:
        self.tokens += int(codes.shape[0])
        self.activation_sum += codes.sum(axis=0, dtype=np.float64)
        self.active_count += (codes > 0).sum(axis=0, dtype=np.int64)


@dataclass
class SAEEncoder:
    w_enc: torch.Tensor
    b_enc: torch.Tensor
    threshold: float
    d_in: int
    d_sae: int
    device: torch.device
    dtype: torch.dtype

    @torch.inference_mode()
    def encode_threshold(self, activations: torch.Tensor) -> torch.Tensor:
        """Fixed-threshold codes: ReLU(pre-activation), retaining raw values above threshold."""
        codes = torch.addmm(self.b_enc, activations, self.w_enc)
        torch.relu_(codes)
        codes.masked_fill_(codes < self.threshold, 0.0)
        return codes


def normalize_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    prefixes = ("_orig_mod.", "module.")
    normalized: dict[str, Any] = {}
    for key, value in state.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
        normalized[key] = value
    return normalized


def safe_torch_load(path: Path) -> dict[str, Any]:
    """Load an ordinary zip checkpoint while avoiding a 3-GB eager CPU copy when supported."""
    load_kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": True}
    try:
        return torch.load(path, mmap=True, **load_kwargs)
    except (TypeError, RuntimeError) as mmap_error:
        log(f"Checkpoint mmap load unavailable ({mmap_error}); falling back to normal loading.")
        try:
            return torch.load(path, **load_kwargs)
        except TypeError:
            # Older PyTorch versions do not implement weights_only.
            return torch.load(path, map_location="cpu")


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is not available.")
    return device


def resolve_dtype(value: str, device: torch.device) -> torch.dtype:
    if value == "float32":
        return torch.float32
    if value == "float16":
        if device.type != "cuda":
            raise ValueError("float16 encoder inference requires CUDA.")
        return torch.float16
    if value == "bfloat16":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise ValueError("bfloat16 was requested, but the selected GPU does not support it.")
        return torch.bfloat16
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if device.type == "cuda" else torch.float32


def load_encoder(args: argparse.Namespace) -> tuple[SAEEncoder, dict[str, Any]]:
    log(f"Loading SAE checkpoint: {args.checkpoint}")
    checkpoint = safe_torch_load(args.checkpoint)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint is not a dictionary and is not a supported SAE checkpoint.")
    model_config = checkpoint.get("model_config", {})
    state = normalize_state_dict(checkpoint.get("state_dict", checkpoint))
    required = {"W_enc", "b_enc"}
    missing = required.difference(state)
    if missing:
        available = ", ".join(sorted(state)[:20])
        raise KeyError(f"Checkpoint misses {sorted(missing)}. Available keys begin: {available}")
    w_enc_cpu = state["W_enc"]
    b_enc_cpu = state["b_enc"]
    if w_enc_cpu.ndim != 2 or b_enc_cpu.ndim != 1:
        raise ValueError("Expected W_enc [d_in, d_sae] and b_enc [d_sae].")
    d_in, d_sae = map(int, w_enc_cpu.shape)
    if b_enc_cpu.shape[0] != d_sae:
        raise ValueError("W_enc and b_enc dimensions disagree.")

    # The BatchTopK encoder computes ReLU((x - b_dec) @ W_enc + b_enc): the
    # decoder bias is subtracted from the input BEFORE the encoder matmul.
    # This is algebraically identical to using an effective encoder bias
    #     b_eff = b_enc - b_dec @ W_enc,
    # which we fold in once here. Skipping it (encoding ReLU(x @ W_enc + b_enc))
    # shifts every pre-activation by a constant and makes the checkpoint's fixed
    # inference threshold -- calibrated WITH b_dec during training -- invalid.
    b_dec_cpu = state.get("b_dec")
    b_dec_folded = False
    if b_dec_cpu is None:
        log("WARNING: checkpoint has no b_dec; assuming zeros. Codes may not match training.")
        effective_b_enc_cpu = b_enc_cpu.float()
    else:
        if b_dec_cpu.ndim != 1 or int(b_dec_cpu.shape[0]) != d_in:
            raise ValueError(f"Expected b_dec [d_in={d_in}], got shape {tuple(b_dec_cpu.shape)}.")
        effective_b_enc_cpu = b_enc_cpu.float() - (b_dec_cpu.float() @ w_enc_cpu.float())
        b_dec_folded = True
    if model_config.get("normalize_input", False):
        raise NotImplementedError(
            "This checkpoint was trained with normalize_input=true. Add the exact training normalization "
            "before using CFS; the supplied project checkpoint has normalize_input=false."
        )
    checkpoint_d_in = model_config.get("d_in")
    checkpoint_d_sae = model_config.get("d_sae")
    if checkpoint_d_in is not None and int(checkpoint_d_in) != d_in:
        raise ValueError("model_config.d_in disagrees with W_enc.")
    if checkpoint_d_sae is not None and int(checkpoint_d_sae) != d_sae:
        raise ValueError("model_config.d_sae disagrees with W_enc.")

    learned_threshold = checkpoint.get("cfs_inference", {}).get("threshold")
    if learned_threshold is None and "inference_threshold" in state:
        learned_threshold = float(state["inference_threshold"].item())
    threshold = float(args.inference_threshold if args.inference_threshold is not None else learned_threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"Invalid SAE inference threshold: {threshold!r}")

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
        torch.set_float32_matmul_precision("high" if args.allow_tf32 else "highest")
        log(f"CUDA device: {torch.cuda.get_device_name(device)}")
    else:
        log("WARNING: CFS is running on CPU and will be substantially slower.")

    encoder = SAEEncoder(
        w_enc=w_enc_cpu.contiguous().to(device=device, dtype=dtype),
        b_enc=effective_b_enc_cpu.contiguous().to(device=device, dtype=dtype),
        threshold=threshold,
        d_in=d_in,
        d_sae=d_sae,
        device=device,
        dtype=dtype,
    )
    metadata = {
        "model_config": as_python(model_config),
        "checkpoint_cfs_inference": as_python(checkpoint.get("cfs_inference", {})),
        "checkpoint_epoch": as_python(checkpoint.get("epoch")),
        "checkpoint_global_step": as_python(checkpoint.get("global_step")),
        "checkpoint_tokens_seen": as_python(checkpoint.get("tokens_seen")),
        "used_inference_threshold": threshold,
        "b_dec_folded_into_encoder_bias": b_dec_folded,
        "encoder_d_in": d_in,
        "encoder_d_sae": d_sae,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
    }
    # The checkpoint also contains optimiser tensors, so release Python references promptly.
    del checkpoint, state, w_enc_cpu, b_enc_cpu, effective_b_enc_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return encoder, metadata


def read_index(args: argparse.Namespace, expected_d_in: int) -> list[dict[str, str]]:
    if not args.index.is_file():
        raise FileNotFoundError(args.index)
    with args.index.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Index CSV has no header.")
        missing = REQUIRED_INDEX_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Index CSV is missing required columns: {sorted(missing)}")
        if args.group_column not in reader.fieldnames:
            raise ValueError(f"Index CSV has no group column {args.group_column!r}.")
        rows = [row for row in reader if row.get("split") == args.data_split]
    if not rows:
        raise ValueError(f"No rows have split={args.data_split!r}.")

    label_set = {row["label"] for row in rows}
    if args.positive_label not in label_set or len(label_set) != 2:
        raise ValueError(
            f"CFS requires exactly two labels including positive-label={args.positive_label!r}; found {sorted(label_set)}."
        )
    if "hidden_dim" in rows[0]:
        mismatched = {row["hidden_dim"] for row in rows if row.get("hidden_dim") not in {"", str(expected_d_in)}}
        if mismatched:
            raise ValueError(f"Index hidden_dim differs from checkpoint d_in={expected_d_in}: {sorted(mismatched)}")
    duplicate_keys = len({row["h5_key"] for row in rows}) != len(rows)
    if duplicate_keys:
        raise ValueError("The CFS index has duplicate h5_key values; each HDF5 matrix must occur once.")
    return rows


def split_groups(rows: list[dict[str, str]], args: argparse.Namespace) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    if not 0 < args.selection_fraction < 1:
        raise ValueError("--selection-fraction must be strictly between 0 and 1 for unbiased evaluation.")
    groups = sorted({row[args.group_column] for row in rows})
    if len(groups) < 2:
        raise ValueError("At least two accession groups are required.")
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_selection = min(len(groups) - 1, max(1, round(len(groups) * args.selection_fraction)))
    selection_groups = set(groups[:n_selection])
    selection = [row for row in rows if row[args.group_column] in selection_groups]
    evaluation = [row for row in rows if row[args.group_column] not in selection_groups]

    for name, subset in (("selection", selection), ("evaluation", evaluation)):
        labels = {row["label"] for row in subset}
        if len(labels) != 2:
            raise ValueError(f"{name} accession split does not contain both labels: {labels}")
    manifest = [
        {args.group_column: group, "partition": "selection" if group in selection_groups else "evaluation"}
        for group in sorted(groups)
    ]
    return selection, evaluation, manifest


def split_by_label(rows: Sequence[dict[str, str]], positive_label: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    positive = [row for row in rows if row["label"] == positive_label]
    negative = [row for row in rows if row["label"] != positive_label]
    if not positive or not negative:
        raise ValueError("Both positive and negative rows are required.")
    return positive, negative


def iter_buffered_regions(
    h5: h5py.File,
    rows: Sequence[dict[str, str]],
    d_in: int,
    read_buffer_tokens: int,
) -> Iterator[tuple[np.ndarray, list[tuple[dict[str, str], int, int]]]]:
    """Yield concatenated activation buffers and (row, start, end) region boundaries."""
    arrays: list[np.ndarray] = []
    regions: list[tuple[dict[str, str], int, int]] = []
    n_tokens = 0
    for row in rows:
        key = row["h5_key"]
        if key not in h5:
            raise KeyError(f"HDF5 does not contain index key {key!r}")
        matrix = np.asarray(h5[key], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != d_in:
            raise ValueError(
                f"HDF5 key {key!r} has shape {matrix.shape}; expected [tokens, {d_in}]."
            )
        if matrix.shape[0] == 0:
            raise ValueError(f"HDF5 key {key!r} contains zero tokens.")
        if arrays and n_tokens + matrix.shape[0] > read_buffer_tokens:
            yield np.concatenate(arrays, axis=0), regions
            arrays, regions, n_tokens = [], [], 0
        start = n_tokens
        n_tokens += int(matrix.shape[0])
        arrays.append(matrix)
        regions.append((row, start, n_tokens))
    if arrays:
        yield np.concatenate(arrays, axis=0), regions


def encode_numpy_buffer(encoder: SAEEncoder, matrix: np.ndarray, batch_size: int) -> Iterator[tuple[int, int, torch.Tensor]]:
    for start in range(0, matrix.shape[0], batch_size):
        end = min(start + batch_size, matrix.shape[0])
        batch = torch.from_numpy(matrix[start:end]).to(device=encoder.device, dtype=encoder.dtype)
        codes = encoder.encode_threshold(batch)
        yield start, end, codes
        del codes, batch


def summarize_rows(
    h5_path: Path,
    rows: Sequence[dict[str, str]],
    encoder: SAEEncoder,
    args: argparse.Namespace,
    name: str,
) -> FeatureSummary:
    summary = FeatureSummary.zeros(encoder.d_sae)
    log(f"CFS discovery scan: {name}, {len(rows):,} regions")
    with h5py.File(h5_path, "r") as h5:
        completed = 0
        for matrix, regions in iter_buffered_regions(h5, rows, encoder.d_in, args.read_buffer_tokens):
            for _, _, codes in encode_numpy_buffer(encoder, matrix, args.batch_size):
                summary.add_codes(codes)
            completed += len(regions)
            if completed % args.progress_every_regions < len(regions):
                log(f"  {name}: {completed:,}/{len(rows):,} regions; {summary.tokens:,} tokens")
    log(f"  {name}: complete ({summary.tokens:,} tokens)")
    return summary


def cfs_ranking(
    positive: FeatureSummary,
    negative: FeatureSummary,
    min_active_tokens: int,
    score: str = "difference",
    ratio_pseudocount: float = 1e-4,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    positive_mean = positive.activation_sum / max(positive.tokens, 1)
    negative_mean = negative.activation_sum / max(negative.tokens, 1)
    delta = positive_mean - negative_mean
    positive_rate = positive.active_count / max(positive.tokens, 1)
    negative_rate = negative.active_count / max(negative.tokens, 1)
    # log2 ratio of activation rates with additive smoothing: a feature firing a
    # handful of times on real and never on shuffled gets a damped (not infinite)
    # score, so specificity is rewarded without rare-feature noise dominating.
    log2_ratio = np.log2((positive_rate + ratio_pseudocount) / (negative_rate + ratio_pseudocount))
    criterion = log2_ratio if score == "ratio" else delta

    total_active = positive.active_count + negative.active_count
    eligible = total_active >= min_active_tokens
    # Ineligible features are retained in the CSV but can never enter top-k.
    priority = np.where(eligible, criterion, -np.inf)
    order = np.argsort(-priority, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(order) + 1)
    rows: list[dict[str, Any]] = []
    for feature_id in range(len(delta)):
        rows.append(
            {
                "feature_id": int(feature_id),
                "selection_rank": int(rank[feature_id]),
                "eligible": bool(eligible[feature_id]),
                "selection_score_mode": score,
                "selection_ranking_criterion": float(criterion[feature_id]),
                "selection_positive_mean_activation": float(positive_mean[feature_id]),
                "selection_negative_mean_activation": float(negative_mean[feature_id]),
                "selection_mean_difference": float(delta[feature_id]),
                "selection_log2_rate_ratio": float(log2_ratio[feature_id]),
                "selection_positive_active_tokens": int(positive.active_count[feature_id]),
                "selection_negative_active_tokens": int(negative.active_count[feature_id]),
                "selection_positive_activation_rate": float(positive_rate[feature_id]),
                "selection_negative_activation_rate": float(negative_rate[feature_id]),
            }
        )
    return rows, order[eligible[order]]


def safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class TokenHitWriter:
    fieldnames = [
        "h5_key",
        "accession",
        "gene_name",
        "label",
        "partition",
        "feature_id",
        "activation",
        "local_token_offset_0based",
        "genome_position_0based",
        "strand",
        "is_rev",
    ]

    def __init__(
        self,
        path: Path,
        feature_ids: np.ndarray,
        positive_label: str,
        min_activation: float,
        max_per_token: int,
        all_labels: bool,
        reverse_complemented_h5: bool,
    ) -> None:
        self.path = path
        self.feature_ids = feature_ids
        self.positive_label = positive_label
        self.min_activation = min_activation
        self.max_per_token = max_per_token
        self.all_labels = all_labels
        self.reverse_complemented_h5 = reverse_complemented_h5
        self.handle = gzip.open(path, "wt", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fieldnames)
        self.writer.writeheader()
        self.n_hits = 0

    def close(self) -> None:
        self.handle.close()

    def write_buffer(self, selected_codes: np.ndarray, regions: Sequence[tuple[dict[str, str], int, int]]) -> None:
        for row, start, end in regions:
            if not self.all_labels and row["label"] != self.positive_label:
                continue
            codes = selected_codes[start:end]
            if self.max_per_token == 1:
                local_features = np.argmax(codes, axis=1)
                values = codes[np.arange(codes.shape[0]), local_features]
                hits = [(offset, int(feature), float(value)) for offset, (feature, value) in enumerate(zip(local_features, values)) if value >= self.min_activation]
            else:
                hits = []
                for offset, values in enumerate(codes):
                    active = np.flatnonzero(values >= self.min_activation)
                    if active.size:
                        active = active[np.argsort(-values[active], kind="stable")[: self.max_per_token]]
                        hits.extend((offset, int(feature), float(values[feature])) for feature in active)
            row_start = safe_int(row.get("row_start"))
            row_end = safe_int(row.get("row_end"))
            is_rev = str(row.get("is_rev", "")).lower() == "true"
            output: list[dict[str, Any]] = []
            for offset, local_feature, activation in hits:
                if row_start is None:
                    genome_position = ""
                elif self.reverse_complemented_h5 and is_rev and row_end is not None:
                    genome_position = row_end - 1 - offset
                else:
                    genome_position = row_start + offset
                output.append(
                    {
                        "h5_key": row["h5_key"],
                        "accession": row.get("accession", ""),
                        "gene_name": row.get("gene_name", ""),
                        "label": row["label"],
                        "partition": row["_partition"],
                        "feature_id": int(self.feature_ids[local_feature]),
                        "activation": activation,
                        "local_token_offset_0based": offset,
                        "genome_position_0based": genome_position,
                        "strand": row.get("strand", ""),
                        "is_rev": row.get("is_rev", ""),
                    }
                )
            self.writer.writerows(output)
            self.n_hits += len(output)


def scan_regions(
    h5_path: Path,
    rows: Sequence[dict[str, str]],
    encoder: SAEEncoder,
    feature_ids: np.ndarray,
    args: argparse.Namespace,
    name: str,
    token_hit_writer: TokenHitWriter | None = None,
) -> tuple[FeatureSummary, list[dict[str, Any]]]:
    """Collect selected-feature token stats and one label-free region score per HDF5 matrix."""
    summary = FeatureSummary.zeros(len(feature_ids))
    region_records: list[dict[str, Any]] = []
    log(f"Region scan: {name}, {len(rows):,} regions")
    with h5py.File(h5_path, "r") as h5:
        completed = 0
        for matrix, regions in iter_buffered_regions(h5, rows, encoder.d_in, args.read_buffer_tokens):
            selected_codes = np.empty((matrix.shape[0], len(feature_ids)), dtype=np.float32)
            for start, end, codes in encode_numpy_buffer(encoder, matrix, args.batch_size):
                selected = codes[:, feature_ids]
                selected_cpu = selected.float().cpu().numpy()
                selected_codes[start:end] = selected_cpu
                summary.add_selected_codes(selected_cpu)
                del selected, selected_cpu
            if token_hit_writer is not None:
                token_hit_writer.write_buffer(selected_codes, regions)
            for row, start, end in regions:
                region_codes = selected_codes[start:end]
                n_tokens = int(end - start)
                any_active = np.any(region_codes > 0, axis=1)
                region_records.append(
                    {
                        "h5_key": row["h5_key"],
                        "accession": row.get("accession", ""),
                        "gene_name": row.get("gene_name", ""),
                        "label": row["label"],
                        "partition": row["_partition"],
                        "n_tokens": n_tokens,
                        "cfs_mean_activation": float(region_codes.mean()),
                        "cfs_max_activation": float(region_codes.max()),
                        "cfs_any_active_fraction": float(any_active.mean()),
                        "cfs_sum_activation": float(region_codes.sum()),
                    }
                )
            completed += len(regions)
            if completed % args.progress_every_regions < len(regions):
                log(f"  {name}: {completed:,}/{len(rows):,} regions")
    return summary, region_records


def binary_labels(records: Sequence[dict[str, Any]], positive_label: str) -> np.ndarray:
    return np.asarray([record["label"] == positive_label for record in records], dtype=bool)


def score_array(records: Sequence[dict[str, Any]], key: str) -> np.ndarray:
    return np.asarray([record[key] for record in records], dtype=np.float64)


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    scores = scores[order]
    tp = fp = 0
    previous_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and scores[j] == scores[i]:
            j += 1
        group = labels[i:j]
        tp += int(group.sum())
        fp += int((~group).sum())
        recall = tp / positives
        precision = tp / max(tp + fp, 1)
        ap += precision * (recall - previous_recall)
        previous_recall = recall
        i = j
    return float(ap)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0  # one-based average rank
        start = end
    positive_rank_sum = ranks[labels].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Choose threshold solely on a selection set, grouping score ties exactly."""
    positives = int(labels.sum())
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    tp = fp = 0
    best = {"threshold": float("inf"), "f1": 0.0, "precision": 0.0, "recall": 0.0}
    i = 0
    while i < len(ordered_scores):
        j = i + 1
        while j < len(ordered_scores) and ordered_scores[j] == ordered_scores[i]:
            j += 1
        group = ordered_labels[i:j]
        tp += int(group.sum())
        fp += int((~group).sum())
        fn = positives - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, EPSILON)
        if f1 > best["f1"]:
            best = {
                "threshold": float(ordered_scores[i]),
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
            }
        i = j
    return best


def threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = scores >= threshold
    tp = int(np.logical_and(predicted, labels).sum())
    fp = int(np.logical_and(predicted, ~labels).sum())
    fn = int(np.logical_and(~predicted, labels).sum())
    tn = int(np.logical_and(~predicted, ~labels).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, EPSILON)
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / max(len(labels), 1)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def region_score_metrics(records: Sequence[dict[str, Any]], positive_label: str) -> dict[str, dict[str, float]]:
    labels = binary_labels(records, positive_label)
    metrics: dict[str, dict[str, float]] = {}
    for key in ("cfs_mean_activation", "cfs_max_activation", "cfs_any_active_fraction", "cfs_sum_activation"):
        scores = score_array(records, key)
        metrics[key] = {"roc_auc": roc_auc(labels, scores), "average_precision": average_precision(labels, scores)}
    return metrics


def feature_evaluation_rows(
    ranking_rows: Sequence[dict[str, Any]],
    selected_ids: np.ndarray,
    positive: FeatureSummary,
    negative: FeatureSummary,
) -> list[dict[str, Any]]:
    rank_by_feature = {row["feature_id"]: row for row in ranking_rows}
    rows: list[dict[str, Any]] = []
    for local_id, feature_id in enumerate(selected_ids):
        pos_active = int(positive.active_count[local_id])
        neg_active = int(negative.active_count[local_id])
        tp, fp = pos_active, neg_active
        fn = positive.tokens - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, EPSILON)
        base = dict(rank_by_feature[int(feature_id)])
        pos_mean = positive.activation_sum[local_id] / max(positive.tokens, 1)
        neg_mean = negative.activation_sum[local_id] / max(negative.tokens, 1)
        base.update(
            {
                "evaluation_positive_mean_activation": float(pos_mean),
                "evaluation_negative_mean_activation": float(neg_mean),
                "evaluation_mean_difference": float(pos_mean - neg_mean),
                "evaluation_positive_active_tokens": pos_active,
                "evaluation_negative_active_tokens": neg_active,
                "evaluation_positive_activation_rate": float(pos_active / max(positive.tokens, 1)),
                "evaluation_negative_activation_rate": float(neg_active / max(negative.tokens, 1)),
                "evaluation_token_precision": float(precision),
                "evaluation_token_recall": float(recall),
                "evaluation_token_f1": float(f1),
            }
        )
        rows.append(base)
    return rows


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.top_k <= 0 or args.batch_size <= 0 or args.read_buffer_tokens <= 0 or args.max_hits_per_token <= 0:
        raise ValueError("--top-k, --batch-size, --read-buffer-tokens and --max-hits-per-token must be positive.")
    for path in (args.h5, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    log(f"Writing CFS outputs to {args.output_dir}")

    encoder, checkpoint_metadata = load_encoder(args)
    rows = read_index(args, encoder.d_in)
    selection_rows, evaluation_rows, split_manifest = split_groups(rows, args)
    for row in selection_rows:
        row["_partition"] = "selection"
    for row in evaluation_rows:
        row["_partition"] = "evaluation"
    write_csv(args.output_dir / "cfs_group_split.csv", split_manifest)

    selection_pos, selection_neg = split_by_label(selection_rows, args.positive_label)
    evaluation_pos, evaluation_neg = split_by_label(evaluation_rows, args.positive_label)
    log(
        "CFS input: "
        f"{len(rows):,} regions, {len(split_manifest):,} accession groups; "
        f"selection={len(selection_rows):,}, evaluation={len(evaluation_rows):,}."
    )

    # Pass 1: all SAE features on selection genomes only, which is the CFS ranking itself.
    selection_pos_summary = summarize_rows(args.h5, selection_pos, encoder, args, "selection / real")
    selection_neg_summary = summarize_rows(args.h5, selection_neg, encoder, args, "selection / shuffled")
    ranking_rows, eligible_order = cfs_ranking(
        selection_pos_summary, selection_neg_summary, args.min_active_tokens,
        score=args.score, ratio_pseudocount=args.ratio_pseudocount,
    )
    if len(eligible_order) < args.top_k:
        raise RuntimeError(
            f"Only {len(eligible_order)} features pass --min-active-tokens={args.min_active_tokens}; "
            "reduce that guard or inspect the learned inference threshold."
        )
    selected_ids = np.asarray(eligible_order[: args.top_k], dtype=np.int64)
    write_csv(args.output_dir / "cfs_feature_ranking.csv", ranking_rows)
    log(
        f"Selected positive-enriched CFS features (score={args.score}): "
        f"{', '.join(map(str, selected_ids.tolist()))}"
    )

    hit_writer: TokenHitWriter | None = None
    if args.write_token_hits:
        min_hit = float(args.hit_min_activation if args.hit_min_activation is not None else encoder.threshold)
        if min_hit < encoder.threshold:
            raise ValueError("--hit-min-activation cannot be lower than the SAE fixed inference threshold.")
        hit_writer = TokenHitWriter(
            args.output_dir / "cfs_token_hits.csv.gz",
            selected_ids,
            args.positive_label,
            min_hit,
            args.max_hits_per_token,
            args.hits_all_labels,
            args.reverse_complemented_h5,
        )

    try:
        # Pass 2: region scores on discovery genomes choose a single aggregation and F1 threshold.
        _, selection_pos_regions = scan_regions(
            args.h5, selection_pos, encoder, selected_ids, args, "selection / real", hit_writer
        )
        _, selection_neg_regions = scan_regions(
            args.h5, selection_neg, encoder, selected_ids, args, "selection / shuffled", hit_writer
        )
        selection_region_records = selection_pos_regions + selection_neg_regions
        selection_region_metrics = region_score_metrics(selection_region_records, args.positive_label)
        chosen_score = max(
            selection_region_metrics,
            key=lambda key: selection_region_metrics[key]["average_precision"],
        )
        selection_labels = binary_labels(selection_region_records, args.positive_label)
        selection_scores = score_array(selection_region_records, chosen_score)
        operating_point = best_f1_threshold(selection_labels, selection_scores)
        log(
            f"Selection chose {chosen_score} (AP={selection_region_metrics[chosen_score]['average_precision']:.4f}); "
            f"F1 threshold={operating_point['threshold']:.6g}."
        )

        # Pass 3: all reported biological performance is on accession-disjoint evaluation genomes.
        evaluation_pos_summary, evaluation_pos_regions = scan_regions(
            args.h5, evaluation_pos, encoder, selected_ids, args, "evaluation / real", hit_writer
        )
        evaluation_neg_summary, evaluation_neg_regions = scan_regions(
            args.h5, evaluation_neg, encoder, selected_ids, args, "evaluation / shuffled", hit_writer
        )
    finally:
        if hit_writer is not None:
            hit_writer.close()

    evaluation_feature_rows = feature_evaluation_rows(
        ranking_rows, selected_ids, evaluation_pos_summary, evaluation_neg_summary
    )
    write_csv(args.output_dir / "cfs_feature_evaluation.csv", evaluation_feature_rows)

    evaluation_region_records = evaluation_pos_regions + evaluation_neg_regions
    evaluation_region_metrics = region_score_metrics(evaluation_region_records, args.positive_label)
    all_region_records = selection_region_records + evaluation_region_records
    threshold = float(operating_point["threshold"])
    for record in all_region_records:
        score = float(record[chosen_score])
        record["selected_score_name"] = chosen_score
        record["selected_score"] = score
        record["selected_score_threshold"] = threshold
        record["predicted_real_intergenic"] = int(score >= threshold)
    write_csv(args.output_dir / "cfs_region_predictions.csv", all_region_records)

    evaluation_labels = binary_labels(evaluation_region_records, args.positive_label)
    held_out_operating_metrics = threshold_metrics(
        evaluation_labels, score_array(evaluation_region_records, chosen_score), threshold
    )
    summary = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "CFS of real versus dinucleotide-shuffled plastid 5' intergenic activation matrices",
        "scientific_scope": (
            "Selected features are candidates enriched in natural intergenic sequence, not validated cis-regulatory "
            "elements; independent CRE annotations or experiments are needed for CRE claims."
        ),
        "arguments": as_python(vars(args)),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "h5py": h5py.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "checkpoint": checkpoint_metadata,
        "counts": {
            "input_regions": len(rows),
            "input_groups": len(split_manifest),
            "selection_regions": len(selection_rows),
            "evaluation_regions": len(evaluation_rows),
            "selection_real_tokens": selection_pos_summary.tokens,
            "selection_shuffled_tokens": selection_neg_summary.tokens,
            "evaluation_real_tokens": evaluation_pos_summary.tokens,
            "evaluation_shuffled_tokens": evaluation_neg_summary.tokens,
        },
        "cfs_score_mode": args.score,
        "cfs_ratio_pseudocount": args.ratio_pseudocount,
        "selected_feature_ids": selected_ids.tolist(),
        "selection_region_metrics": selection_region_metrics,
        "chosen_region_score": chosen_score,
        "selection_operating_point": operating_point,
        "evaluation_region_metrics": evaluation_region_metrics,
        "evaluation_operating_metrics": held_out_operating_metrics,
        "token_hits_written": 0 if hit_writer is None else hit_writer.n_hits,
    }
    with (args.output_dir / "cfs_summary.json").open("w") as handle:
        json.dump(as_python(summary), handle, indent=2, sort_keys=True)
        handle.write("\n")

    log("CFS complete.")
    log(
        f"Held-out region performance using {chosen_score}: "
        f"AUROC={evaluation_region_metrics[chosen_score]['roc_auc']:.4f}, "
        f"AP={evaluation_region_metrics[chosen_score]['average_precision']:.4f}, "
        f"F1={held_out_operating_metrics['f1']:.4f}."
    )
    log("Read cfs_summary.json and cfs_feature_evaluation.csv first; do not interpret shuffled-vs-real scores as CRE validation.")


if __name__ == "__main__":
    main()
