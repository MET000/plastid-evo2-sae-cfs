#!/usr/bin/env python3
"""Train a BatchTopK SAE on Evo2 intergenic activations stored in HDF5.

The script is deliberately model-agnostic: Evo2 has already produced the
activations, so it only reads the per-region ``[length, hidden_dim]`` matrices
from HDF5.  It follows the BatchTopK construction used in the Evo2 paper:

* a wide, one-hidden-layer SAE;
* hard BatchTopK sparsity (keep ``k * batch_size`` positive pre-activations);
* unit-norm decoder rows; and
* an auxiliary reconstruction loss for dead features.

It trains on real regions only (``label == 1`` by default).  The split is made
at the biological-genome level (``accession`` by default), so a real region and
its shuffled counterpart always belong to the same split.  The output manifest
labels 80% of genomes ``train`` and the remaining 20% ``cfs``; the latter is
reserved for Contrastive Feature Search after SAE training.

The raw BatchTopK code is batch-dependent.  In addition to the trained model,
the checkpoint therefore records an exponential-moving-average BatchTopK
threshold.  A later CFS script can use that threshold as a batch-independent
JumpReLU-style inference gate, as done by SAELens.  It can also reproduce raw
BatchTopK codes by encoding real/shuffled pairs in the same fixed batch.

Example
-------
python train_batchtopk_sae.py \
  --h5 intergenic_embeddings.h5 \
  --index regions_index.csv \
  --output-dir outputs/batchtopk_intergenic \
  --expansion-factor 4 --average-k 32 --batch-size 4096 --epochs 4

For the Evo2-paper-sized dictionary, use ``--expansion-factor 8
--average-k 64`` if GPU memory permits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    """Architecture and sparsity settings stored in every checkpoint."""

    d_in: int
    d_sae: int
    average_k: int
    aux_k: int
    aux_coef: float
    dead_tokens_threshold: int
    normalize_input: bool
    threshold_ema: float


class BatchTopKSAE(nn.Module):
    """One-layer BatchTopK sparse autoencoder.

    ``average_k`` is the desired *mean* number of active latents per activation
    vector.  For a batch of B vectors, the forward pass retains the largest
    ``average_k * B`` positive pre-activations globally over the batch.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not 0 < config.average_k <= config.d_sae:
            raise ValueError("average_k must be in [1, d_sae]")
        if config.aux_k < 1:
            raise ValueError("aux_k must be positive")

        self.config = config
        self.W_enc = nn.Parameter(torch.empty(config.d_in, config.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(config.d_sae))
        self.W_dec = nn.Parameter(torch.empty(config.d_sae, config.d_in))
        self.b_dec = nn.Parameter(torch.zeros(config.d_in))

        # Count inactivity in input-token units, matching the Evo2 paper's
        # definition of a feature dead for a number of training inputs.
        self.register_buffer("tokens_since_active", torch.zeros(config.d_sae, dtype=torch.long))
        self.register_buffer("inference_threshold", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("threshold_initialized", torch.tensor(False, dtype=torch.bool))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        # Initialize the decoder as the transposed encoder and normalize its
        # rows.  This is the standard TopK/BatchTopK initialization.
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.t())
        self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Constrain every decoder feature vector to unit L2 norm."""
        norms = self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.W_dec.div_(norms)

    @torch.no_grad()
    def project_decoder_gradient(self) -> None:
        """Remove radial decoder gradients before the optimizer update."""
        if self.W_dec.grad is None:
            return
        unit = self.W_dec / self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        radial = (self.W_dec.grad * unit).sum(dim=1, keepdim=True) * unit
        self.W_dec.grad.sub_(radial)

    def _normalize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if not self.config.normalize_input:
            return x, None, None
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        return (x - mean) / std, mean, std

    def pre_activations(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return ReLU pre-activations plus normalization bookkeeping."""
        x_norm, mean, std = self._normalize_input(x)
        pre = F.relu((x_norm - self.b_dec) @ self.W_enc + self.b_enc)
        return pre, x_norm, mean, std

    def _batch_topk(self, pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep the top ``average_k * batch_size`` values over the whole batch."""
        keep = min(self.config.average_k * pre.shape[0], pre.numel())
        values, indices = torch.topk(pre.reshape(-1), k=keep, sorted=False)
        codes = torch.zeros_like(pre.reshape(-1))
        codes.scatter_(0, indices, values)
        return codes.reshape_as(pre), values

    def _auxiliary_loss(self, pre: torch.Tensor, residual: torch.Tensor, dead_mask: torch.Tensor) -> torch.Tensor:
        """Use currently dead features to reconstruct the detached residual."""
        if not bool(dead_mask.any()):
            return residual.new_zeros(())

        dead_pre = pre[:, dead_mask]
        aux_k = min(self.config.aux_k, dead_pre.shape[1])
        values, indices = torch.topk(dead_pre, k=aux_k, dim=-1, sorted=False)
        aux_codes = torch.zeros_like(dead_pre).scatter(-1, indices, values)
        aux_reconstruction = aux_codes @ self.W_dec[dead_mask]
        return F.mse_loss(aux_reconstruction.float(), residual.float())

    @torch.no_grad()
    def _update_feature_state(self, codes: torch.Tensor, kept_values: torch.Tensor) -> None:
        active = codes.detach().ne(0).any(dim=0)
        token_count = codes.shape[0]
        self.tokens_since_active.copy_(
            torch.where(active, torch.zeros_like(self.tokens_since_active), self.tokens_since_active + token_count)
        )
        batch_threshold = kept_values.detach().float().min()
        if not bool(self.threshold_initialized):
            self.inference_threshold.copy_(batch_threshold)
            self.threshold_initialized.fill_(True)
        else:
            ema = self.config.threshold_ema
            self.inference_threshold.mul_(ema).add_(batch_threshold * (1.0 - ema))

    def _reset_optimizer_state(self, optimizer: torch.optim.Optimizer, feature_idx: torch.Tensor) -> None:
        """Zero the Adam moments of resampled features so they restart cleanly."""
        for param, dim in ((self.W_enc, 1), (self.W_dec, 0), (self.b_enc, 0)):
            state = optimizer.state.get(param)
            if not state:
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    state[key].index_fill_(dim, feature_idx, 0.0)

    @torch.no_grad()
    def resample_dead_features(
        self,
        x: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        dead_threshold: int,
        scale: float,
        max_fraction: float,
    ) -> int:
        """Anthropic-style dead-feature resampling.

        Features inactive for ``dead_threshold`` input tokens are reinitialised
        towards inputs the current model reconstructs poorly (sampled with
        probability proportional to squared reconstruction error), and their
        Adam moments are reset so they can move again. At most
        ``max_fraction * d_sae`` features are revived per call (the longest-dead
        ones) to keep the update from destabilising training.
        """
        dead_mask = self.tokens_since_active >= dead_threshold
        if not bool(dead_mask.any()):
            return 0
        cap = max(1, int(self.config.d_sae * max_fraction))
        if int(dead_mask.sum()) > cap:
            longest = torch.argsort(self.tokens_since_active, descending=True)[:cap]
            keep = torch.zeros_like(dead_mask)
            keep[longest] = True
            dead_mask = dead_mask & keep
        dead_idx = dead_mask.nonzero(as_tuple=True)[0]
        n_pick = min(int(dead_idx.numel()), x.shape[0])
        if n_pick == 0:
            return 0

        x_norm, _, _ = self._normalize_input(x)
        pre, _, _, _ = self.pre_activations(x)
        codes, _ = self._batch_topk(pre)
        recon = codes @ self.W_dec + self.b_dec
        err = ((x_norm - recon) ** 2).sum(dim=-1)
        if float(err.sum()) <= 0:
            return 0
        picked = torch.multinomial(err / err.sum(), n_pick, replacement=False)
        sel = dead_idx[:n_pick]

        dirs = x_norm[picked].float() - self.b_dec
        unit = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        alive = ~dead_mask
        alive_norm = (self.W_enc[:, alive].norm(dim=0).mean()
                      if bool(alive.any()) else self.W_enc.norm(dim=0).mean())
        self.W_dec[sel] = unit.to(self.W_dec.dtype)
        self.W_enc[:, sel] = (unit * (alive_norm * scale)).t().to(self.W_enc.dtype)
        self.b_enc[sel] = 0.0
        self._reset_optimizer_state(optimizer, sel)
        self.tokens_since_active[sel] = 0
        return int(n_pick)

    def encode_batchtopk(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw, batch-dependent BatchTopK feature activations."""
        pre, _, _, _ = self.pre_activations(x)
        codes, _ = self._batch_topk(pre)
        return codes

    def encode_threshold(self, x: torch.Tensor) -> torch.Tensor:
        """Return batch-independent codes using the learned EMA threshold.

        This is intended for later genome-wide CFS/prediction.  It parallels the
        BatchTopK-to-JumpReLU inference conversion used in SAELens.
        """
        if not bool(self.threshold_initialized):
            raise RuntimeError("No BatchTopK threshold has been observed; train the model first.")
        pre, _, _, _ = self.pre_activations(x)
        return pre * (pre >= self.inference_threshold.to(dtype=pre.dtype)).to(pre.dtype)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        pre, x_norm, mean, std = self.pre_activations(x)
        dead_before_update = self.tokens_since_active >= self.config.dead_tokens_threshold
        codes, kept_values = self._batch_topk(pre)

        reconstruction_norm = codes @ self.W_dec + self.b_dec
        reconstruction = reconstruction_norm
        if mean is not None and std is not None:
            reconstruction = reconstruction_norm * std + mean

        reconstruction_loss = F.mse_loss(reconstruction.float(), x.float())
        # The primary reconstruction uses active features.  The detached residual
        # gives dead features an independent path to become useful.
        residual = (x_norm - reconstruction_norm).detach()
        aux_loss = self._auxiliary_loss(pre, residual, dead_before_update)
        loss = reconstruction_loss + self.config.aux_coef * aux_loss

        self._update_feature_state(codes, kept_values)
        variance = x.float().var(unbiased=False).clamp_min(1e-8)
        return {
            "loss": loss,
            "reconstruction_loss": reconstruction_loss.detach(),
            "aux_loss": aux_loss.detach(),
            "fvu": (reconstruction_loss.detach() / variance),
            "l0": codes.detach().ne(0).sum(dim=-1).float().mean(),
            "dead_features": dead_before_update.sum().detach(),
        }


class H5ActivationBatches:
    """Stream shuffled, pre-formed batches from hierarchical HDF5 datasets.

    Each HDF5 path in ``keys`` must refer to a ``[region_length, d_in]`` matrix.
    Regions are read one at a time, mixed in a bounded in-memory row buffer, and
    yielded as float16 CPU tensors.  The training loop transfers/casts batches
    to the selected device.
    """

    def __init__(
        self,
        h5_path: Path,
        keys: Sequence[str],
        batch_size: int,
        shuffle_buffer_rows: int,
        seed: int,
        epoch: int,
        drop_last: bool = True,
    ) -> None:
        self.h5_path = h5_path
        self.keys = list(keys)
        self.batch_size = batch_size
        self.shuffle_buffer_rows = max(shuffle_buffer_rows, batch_size)
        self.seed = seed
        self.epoch = epoch
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch)
        key_order = rng.permutation(self.keys)
        pending: list[np.ndarray] = []
        pending_rows = 0
        leftover: np.ndarray | None = None

        def flush(force: bool = False) -> tuple[list[torch.Tensor], np.ndarray | None, list[np.ndarray], int]:
            nonlocal leftover, pending, pending_rows
            parts: list[np.ndarray] = ([] if leftover is None else [leftover]) + pending
            total_rows = sum(part.shape[0] for part in parts)
            if not parts or (not force and total_rows < self.shuffle_buffer_rows):
                return [], leftover, pending, pending_rows
            mixed = np.concatenate(parts, axis=0)
            rng.shuffle(mixed)
            usable = (mixed.shape[0] // self.batch_size) * self.batch_size
            batches = [
                torch.from_numpy(mixed[start : start + self.batch_size].copy())
                for start in range(0, usable, self.batch_size)
            ]
            leftover = mixed[usable:] if usable < mixed.shape[0] else None
            pending = []
            pending_rows = 0
            return batches, leftover, pending, pending_rows

        with h5py.File(self.h5_path, "r") as h5:
            for key in key_order:
                key = str(key)
                if key not in h5:
                    raise KeyError(f"HDF5 key missing during training: {key}")
                activation = h5[key][...]
                if activation.ndim != 2:
                    raise ValueError(f"{key} must be 2-D, got shape {activation.shape}")
                rng.shuffle(activation)
                pending.append(activation)
                pending_rows += activation.shape[0]
                batches, leftover, pending, pending_rows = flush(force=False)
                yield from batches

        batches, leftover, pending, pending_rows = flush(force=True)
        yield from batches
        if leftover is not None and not self.drop_last:
            yield torch.from_numpy(leftover.copy())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a BatchTopK SAE on real intergenic Evo2 HDF5 activations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--h5", type=Path, required=True, help="Hierarchical HDF5 activation file.")
    parser.add_argument("--index", type=Path, required=True, help="CSV containing h5_key, label, and grouping columns.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints, logs, and split manifest.")
    parser.add_argument("--positive-label", type=int, default=1, help="Label used for real/natural intergenic regions.")
    parser.add_argument("--group-column", default="accession", help="Column that keeps real/shuffled genome pairs together.")
    parser.add_argument("--train-fraction", type=float, default=0.8, help="Fraction of genome groups used for SAE fitting.")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Reuse a prior region_splits.csv instead of making a new split.")
    parser.add_argument("--overwrite-split", action="store_true", help="Create a new split even if output-dir already contains one.")

    parser.add_argument("--expansion-factor", type=int, default=4, help="d_sae = expansion_factor * hidden_dim.")
    parser.add_argument("--d-sae", type=int, default=None, help="Explicit SAE width; overrides expansion-factor.")
    parser.add_argument("--average-k", type=int, default=32, help="Average active features per activation vector.")
    parser.add_argument("--aux-k", type=int, default=512, help="Top-k used by the dead-feature auxiliary reconstruction.")
    parser.add_argument("--aux-coef", type=float, default=1 / 32, help="Weight of dead-feature auxiliary loss.")
    parser.add_argument("--dead-tokens-threshold", type=int, default=10_000_000, help="Inputs without firing before a feature is dead.")
    parser.add_argument("--normalize-input", action="store_true", help="Per-vector standardization before encoding (off by default).")
    parser.add_argument("--threshold-ema", type=float, default=0.99, help="EMA coefficient for batch-independent inference threshold.")

    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--shuffle-buffer-rows", type=int, default=16_384, help="Rows mixed in RAM before forming batches.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on total optimizer updates.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Adam learning rate, matching the Evo2 SAE starting point.")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--decay-fraction", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Use CUDA mixed precision when available.")
    parser.add_argument("--device", default=None, help="cuda, cuda:0, cpu, etc.; automatic if omitted.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-steps", type=int, default=1000)
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint from this script to resume.")

    parser.add_argument("--log-steps", type=int, default=100, help="Append per-step metrics to metrics_steps.csv every N steps (0 disables).")
    parser.add_argument("--resample-steps", type=int, default=0, help="Resample dead features every N steps (0 disables resampling).")
    parser.add_argument("--resample-dead-threshold", type=int, default=2_000_000, help="Tokens of inactivity before a feature is eligible for resampling.")
    parser.add_argument("--resample-scale", type=float, default=0.2, help="Encoder-norm fraction applied to resampled features.")
    parser.add_argument("--resample-max-fraction", type=float, default=0.05, help="Max fraction of the dictionary resampled per event.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str | None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate_inputs(index: pd.DataFrame, args: argparse.Namespace) -> None:
    required = {"h5_key", "label", args.group_column, "region_len", "hidden_dim"}
    missing = required.difference(index.columns)
    if missing:
        raise ValueError(f"Index is missing required columns: {sorted(missing)}")
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError("train-fraction must be between 0 and 1")
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if not 0.0 <= args.warmup_fraction < 1.0 or not 0.0 <= args.decay_fraction < 1.0:
        raise ValueError("warmup/decay fractions must be in [0, 1)")
    if args.warmup_fraction + args.decay_fraction >= 1.0:
        raise ValueError("warmup-fraction + decay-fraction must be < 1")


def make_or_load_split(index: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, Path]:
    """Create/reuse a group-level split and write all labels for later CFS."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    default_manifest = args.output_dir / "region_splits.csv"
    manifest_path = args.split_manifest or default_manifest

    if manifest_path.exists() and not args.overwrite_split:
        manifest = pd.read_csv(manifest_path)
        required = {"h5_key", "split"}
        if not required.issubset(manifest.columns):
            raise ValueError(f"Existing split manifest lacks {sorted(required)}: {manifest_path}")
        split_lookup = manifest[["h5_key", "split"]].drop_duplicates("h5_key")
        merged = index.merge(split_lookup, on="h5_key", how="left", validate="one_to_one")
        if merged["split"].isna().any():
            missing = merged.loc[merged["split"].isna(), "h5_key"].head(5).tolist()
            raise ValueError(f"Split manifest does not cover current index; examples: {missing}")
        return merged, manifest_path

    groups = pd.Index(index[args.group_column].astype(str).unique())
    if len(groups) < 2:
        raise ValueError(f"Need at least two unique {args.group_column!r} values for an 80/20 split.")
    rng = np.random.default_rng(args.seed)
    shuffled_groups = groups.to_numpy(copy=True)
    rng.shuffle(shuffled_groups)
    n_train = min(max(1, int(math.floor(args.train_fraction * len(groups)))), len(groups) - 1)
    train_groups = set(shuffled_groups[:n_train])
    split = np.where(index[args.group_column].astype(str).isin(train_groups), "train", "cfs")
    manifest = index.copy()
    manifest["split"] = split
    manifest.to_csv(default_manifest, index=False)
    return manifest, default_manifest


def validate_h5_records(h5_path: Path, keys: Sequence[str], expected_dim: int) -> int:
    """Validate all training datasets once and return their total token count."""
    total_rows = 0
    with h5py.File(h5_path, "r") as h5:
        for key in keys:
            if key not in h5:
                raise KeyError(f"Index key is absent from HDF5: {key}")
            shape = h5[key].shape
            if len(shape) != 2 or shape[1] != expected_dim:
                raise ValueError(f"{key} has shape {shape}; expected [length, {expected_dim}]")
            total_rows += shape[0]
    return total_rows


def trapezoid_lr_lambda(step: int, total_steps: int, warmup_fraction: float, decay_fraction: float) -> float:
    """Warm up, hold, then linearly decay to zero (Evo2-paper-style schedule)."""
    if total_steps <= 1:
        return 1.0
    warmup = max(1, int(total_steps * warmup_fraction)) if warmup_fraction else 0
    decay = max(1, int(total_steps * decay_fraction)) if decay_fraction else 0
    if warmup and step < warmup:
        return float(step + 1) / float(warmup)
    if decay and step >= total_steps - decay:
        return max(0.0, float(total_steps - step) / float(decay))
    return 1.0


def save_checkpoint(
    path: Path,
    model: BatchTopKSAE,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    epoch: int,
    global_step: int,
    tokens_seen: int,
    args: argparse.Namespace,
    split_manifest: Path,
    resampled_total: int = 0,
) -> None:
    payload = {
        "format_version": 1,
        "model_config": asdict(model.config),
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "resampled_total": resampled_total,
        "split_manifest": str(split_manifest.resolve()),
        "training_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "cfs_inference": {
            "recommended_mode": "threshold",
            "threshold": float(model.inference_threshold.item()),
            "note": "Use threshold codes for batch-independent genome scans, or raw BatchTopK codes with a fixed paired batching policy.",
        },
    }
    torch.save(payload, path)


def append_metrics(path: Path, row: dict[str, float | int]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    if not args.h5.exists():
        raise FileNotFoundError(args.h5)
    if not args.index.exists():
        raise FileNotFoundError(args.index)
    set_seed(args.seed)

    index = pd.read_csv(args.index)
    validate_inputs(index, args)
    split_index, split_manifest = make_or_load_split(index, args)
    label_values = pd.to_numeric(split_index["label"], errors="raise")
    train_regions = split_index.loc[(split_index["split"] == "train") & (label_values == args.positive_label)].copy()
    cfs_regions = split_index.loc[split_index["split"] == "cfs"].copy()
    if train_regions.empty:
        raise ValueError("No real training regions selected; check label and split settings.")
    if cfs_regions.empty:
        raise ValueError("No CFS holdout regions selected; check train-fraction/group column.")

    hidden_dims = train_regions["hidden_dim"].astype(int).unique()
    if len(hidden_dims) != 1:
        raise ValueError(f"Training regions have inconsistent hidden dimensions: {hidden_dims.tolist()}")
    d_in = int(hidden_dims[0])
    d_sae = args.d_sae or args.expansion_factor * d_in
    model_config = ModelConfig(
        d_in=d_in,
        d_sae=d_sae,
        average_k=args.average_k,
        aux_k=args.aux_k,
        aux_coef=args.aux_coef,
        dead_tokens_threshold=args.dead_tokens_threshold,
        normalize_input=args.normalize_input,
        threshold_ema=args.threshold_ema,
    )
    if args.average_k > d_sae:
        raise ValueError("average-k cannot exceed d-sae")

    train_keys = train_regions["h5_key"].astype(str).tolist()
    total_train_tokens = validate_h5_records(args.h5, train_keys, d_in)
    steps_per_epoch = total_train_tokens // args.batch_size
    if steps_per_epoch < 1:
        raise ValueError(
            f"Only {total_train_tokens} training activations for batch size {args.batch_size}; reduce --batch-size."
        )
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    decay_steps = max(1, int(total_steps * args.decay_fraction)) if args.decay_fraction else 0

    device = choose_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "training_config.json").open("w") as handle:
        json.dump(
            {
                "model_config": asdict(model_config),
                "training_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "split_manifest": str(split_manifest.resolve()),
                "train_regions": int(len(train_regions)),
                "cfs_regions_all_labels": int(len(cfs_regions)),
                "train_tokens": int(total_train_tokens),
            },
            handle,
            indent=2,
        )

    print(f"Device: {device} (AMP={use_amp})")
    print(f"Real intergenic training regions: {len(train_regions):,}; tokens: {total_train_tokens:,}")
    print(f"CFS holdout regions (real + shuffled): {len(cfs_regions):,}")
    print(f"SAE: d_in={d_in}, d_sae={d_sae}, average_k={args.average_k}")
    print(f"Split manifest: {split_manifest}")

    model = BatchTopKSAE(model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: trapezoid_lr_lambda(
            step, total_steps, args.warmup_fraction, args.decay_fraction
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    global_step = 0
    tokens_seen = 0
    resampled_total = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        if checkpoint["model_config"] != asdict(model_config):
            raise ValueError("Resume checkpoint model_config does not match current architecture.")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        tokens_seen = int(checkpoint["tokens_seen"])
        resampled_total = int(checkpoint.get("resampled_total", 0))
        print(f"Resumed from {args.resume} at epoch={start_epoch}, step={global_step}")

    metrics_path = args.output_dir / "metrics.csv"
    step_metrics_path = args.output_dir / "metrics_steps.csv"
    stop = False
    for epoch in range(start_epoch, args.epochs):
        model.train()
        sums = {"loss": 0.0, "reconstruction_loss": 0.0, "aux_loss": 0.0, "fvu": 0.0, "l0": 0.0, "dead": 0.0}
        epoch_batches = 0
        batch_stream = H5ActivationBatches(
            h5_path=args.h5,
            keys=train_keys,
            batch_size=args.batch_size,
            shuffle_buffer_rows=args.shuffle_buffer_rows,
            seed=args.seed,
            epoch=epoch,
            drop_last=True,
        )
        for batch in batch_stream:
            if args.max_steps is not None and global_step >= args.max_steps:
                stop = True
                break
            batch = batch.to(device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                result = model(batch)
                loss = result["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            model.project_decoder_gradient()
            if args.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            model.normalize_decoder()
            scheduler.step()

            # Dead-feature resampling: skip the LR-decay tail, where a revived
            # feature would have almost no learning rate left to specialise.
            if (args.resample_steps and global_step > 0
                    and global_step % args.resample_steps == 0
                    and global_step < total_steps - decay_steps):
                n_res = model.resample_dead_features(
                    batch, optimizer,
                    dead_threshold=args.resample_dead_threshold,
                    scale=args.resample_scale,
                    max_fraction=args.resample_max_fraction,
                )
                if n_res:
                    model.normalize_decoder()
                    resampled_total += n_res
                    print(f"  [resample] step {global_step}: revived {n_res} "
                          f"features (cumulative {resampled_total})", flush=True)

            batch_rows = batch.shape[0]
            tokens_seen += batch_rows
            global_step += 1
            epoch_batches += 1
            sums["loss"] += float(loss.detach().item())
            sums["reconstruction_loss"] += float(result["reconstruction_loss"].item())
            sums["aux_loss"] += float(result["aux_loss"].item())
            sums["fvu"] += float(result["fvu"].item())
            sums["l0"] += float(result["l0"].item())
            sums["dead"] += float(result["dead_features"].item())

            if args.checkpoint_steps and global_step % args.checkpoint_steps == 0:
                save_checkpoint(
                    args.output_dir / f"checkpoint_step_{global_step:08d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    global_step,
                    tokens_seen,
                    args,
                    split_manifest,
                    resampled_total,
                )

            if args.log_steps and global_step % args.log_steps == 0:
                live = int((model.tokens_since_active < model_config.dead_tokens_threshold).sum())
                append_metrics(step_metrics_path, {
                    "global_step": global_step,
                    "tokens_seen": tokens_seen,
                    "lr": optimizer.param_groups[0]["lr"],
                    "loss": float(loss.detach().item()),
                    "reconstruction_loss": float(result["reconstruction_loss"].item()),
                    "aux_loss": float(result["aux_loss"].item()),
                    "fvu": float(result["fvu"].item()),
                    "l0": float(result["l0"].item()),
                    "dead_features": int(result["dead_features"].item()),
                    "live_features": live,
                    "resampled_total": resampled_total,
                    "inference_threshold": float(model.inference_threshold.item()),
                })

        if epoch_batches == 0:
            raise RuntimeError("No complete training batches were produced.")
        row: dict[str, float | int] = {
            "epoch": epoch,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "lr": optimizer.param_groups[0]["lr"],
            "loss": sums["loss"] / epoch_batches,
            "reconstruction_loss": sums["reconstruction_loss"] / epoch_batches,
            "aux_loss": sums["aux_loss"] / epoch_batches,
            "fvu": sums["fvu"] / epoch_batches,
            "mean_l0": sums["l0"] / epoch_batches,
            "mean_dead_features": sums["dead"] / epoch_batches,
            "resampled_total": resampled_total,
            "inference_threshold": float(model.inference_threshold.item()),
        }
        append_metrics(metrics_path, row)
        print(
            "epoch={epoch} step={global_step} loss={loss:.5f} recon={reconstruction_loss:.5f} "
            "fvu={fvu:.4f} l0={mean_l0:.2f} dead={mean_dead_features:.1f} threshold={inference_threshold:.6f}".format(
                **row
            )
        )
        save_checkpoint(
            args.output_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            global_step,
            tokens_seen,
            args,
            split_manifest,
            resampled_total,
        )
        if stop:
            break

    print(f"Training complete. Checkpoint: {args.output_dir / 'last.pt'}")
    print("For CFS, use region_splits.csv split='cfs' and encode real/shuffled pairs with the saved threshold or a fixed paired BatchTopK policy.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
