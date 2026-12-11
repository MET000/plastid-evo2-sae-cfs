#!/usr/bin/env python3
"""Diagnose feature utilisation of a trained BatchTopK SAE.

Loads a checkpoint from ``train_batchtopk_sae*.py`` and measures, on a chosen
split of the HDF5 activations, how often each dictionary feature fires under the
*inference* gate the CFS step will actually use (the saved EMA threshold). It
reports the firing-rate distribution, the fraction of dead/near-dead features,
and a real-vs-shuffled activation contrast that is directly useful for
Contrastive Feature Search.

It also reads the model's own ``tokens_since_active`` buffer, i.e. the
training-time dead snapshot, so you can compare "dead during training" with
"dead under the inference gate".

Example
-------
python diagnose_dead_features.py \
  --checkpoint SAE_outputs/batchtopk_intergenic/last.pt \
  --splits     SAE_outputs/batchtopk_intergenic/region_splits.csv \
  --h5         results_sliced_2000_bis/intergenic_embeddings.h5 \
  --split cfs --out SAE_outputs/batchtopk_intergenic/dead_report

Outputs ``<out>_per_feature.csv`` and ``<out>_summary.json`` plus a printed
histogram.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_batchtopk_sae_resample import BatchTopKSAE, ModelConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Measure per-feature firing rate of a trained BatchTopK SAE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", type=Path, required=True, help="last.pt from the trainer.")
    p.add_argument("--splits", type=Path, required=True,
                   help="region_splits.csv (has h5_key, split, label).")
    p.add_argument("--h5", type=Path, required=True, help="HDF5 activation file.")
    p.add_argument("--split", default="cfs", choices=["cfs", "train", "all"],
                   help="Which partition to evaluate feature usage on.")
    p.add_argument("--max-regions", type=int, default=None,
                   help="Subsample this many regions (random) for a faster estimate.")
    p.add_argument("--chunk-tokens", type=int, default=4096,
                   help="Tokens encoded per forward pass.")
    p.add_argument("--device", default=None, help="cuda / cpu; auto if omitted.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="Output path stem.")
    return p.parse_args()


def load_model(ckpt_path: Path, device: torch.device) -> tuple[BatchTopKSAE, dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    model = BatchTopKSAE(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    if not bool(model.threshold_initialized):
        raise RuntimeError("Checkpoint has no inference threshold; cannot gate.")
    return model, ck


@torch.no_grad()
def count_activations(model: BatchTopKSAE, h5_path: Path, rows: pd.DataFrame,
                      chunk_tokens: int, device: torch.device):
    d_sae = model.config.d_sae
    thr = model.inference_threshold.to(device)
    counts = torch.zeros(d_sae, dtype=torch.long, device=device)
    counts_real = torch.zeros(d_sae, dtype=torch.long, device=device)
    counts_shuf = torch.zeros(d_sae, dtype=torch.long, device=device)
    tot = {"all": 0, "real": 0, "shuf": 0}

    buf_x: list[np.ndarray] = []
    buf_lab: list[np.ndarray] = []
    buf_rows = 0

    def flush():
        nonlocal buf_x, buf_lab, buf_rows
        if not buf_x:
            return
        x = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(device).float()
        lab = torch.from_numpy(np.concatenate(buf_lab, axis=0)).to(device)
        pre = model.pre_activations(x)[0]        # ReLU pre-activations
        active = pre >= thr                       # global JumpReLU gate (bool)
        real = lab == 1
        counts.add_(active.sum(dim=0).long())
        counts_real.add_(active[real].sum(dim=0).long())
        counts_shuf.add_(active[~real].sum(dim=0).long())
        tot["all"] += int(active.shape[0])
        tot["real"] += int(real.sum())
        tot["shuf"] += int((~real).sum())
        buf_x, buf_lab, buf_rows = [], [], 0

    with h5py.File(h5_path, "r") as h5:
        for key, label in zip(rows["h5_key"].astype(str), rows["label"].astype(int)):
            if key not in h5:
                continue
            a = h5[key][...]
            if a.ndim != 2:
                continue
            buf_x.append(a)
            buf_lab.append(np.full(a.shape[0], label, dtype=np.int64))
            buf_rows += a.shape[0]
            if buf_rows >= chunk_tokens:
                flush()
    flush()
    return (counts.cpu().numpy(), counts_real.cpu().numpy(),
            counts_shuf.cpu().numpy(), tot)


def ascii_histogram(rates_nonzero: np.ndarray) -> str:
    if rates_nonzero.size == 0:
        return "  (no active features)"
    logs = np.log10(rates_nonzero)
    edges = np.arange(np.floor(logs.min()), np.ceil(logs.max()) + 1)
    hist, _ = np.histogram(logs, bins=edges)
    peak = max(int(hist.max()), 1)
    lines = []
    for i, c in enumerate(hist):
        bar = "#" * int(40 * c / peak)
        lines.append(f"  10^{edges[i]:+.0f}..10^{edges[i + 1]:+.0f}  {c:7d}  {bar}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = load_model(args.checkpoint, device)
    cfg = model.config

    splits = pd.read_csv(args.splits)
    for col in ("h5_key", "split", "label"):
        if col not in splits.columns:
            raise ValueError(f"{args.splits} lacks column {col!r}")
    rows = splits if args.split == "all" else splits[splits["split"] == args.split]
    rows = rows.copy()
    if args.max_regions is not None and len(rows) > args.max_regions:
        rows = rows.sample(n=args.max_regions, random_state=args.seed)
    if rows.empty:
        raise ValueError(f"No regions for split={args.split!r}.")

    print(f"Device={device}  d_sae={cfg.d_sae}  average_k={cfg.average_k}  "
          f"threshold={float(model.inference_threshold):.6f}")
    print(f"Evaluating split={args.split!r} on {len(rows):,} regions...")

    counts, counts_real, counts_shuf, tot = count_activations(
        model, args.h5, rows, args.chunk_tokens, device)

    rate = counts / max(tot["all"], 1)
    rate_real = counts_real / max(tot["real"], 1)
    rate_shuf = counts_shuf / max(tot["shuf"], 1)
    tsa = model.tokens_since_active.cpu().numpy()

    dead_gate = int((counts == 0).sum())
    near = {f"<{t:g}": int(((rate > 0) & (rate < t)).sum()) for t in (1e-5, 1e-4, 1e-3)}
    dead_train = int((tsa >= cfg.dead_tokens_threshold).sum())
    only_real = int(((counts_real > 0) & (counts_shuf == 0)).sum())
    only_shuf = int(((counts_shuf > 0) & (counts_real == 0)).sum())
    both = int(((counts_real > 0) & (counts_shuf > 0)).sum())
    mean_l0 = counts.sum() / max(tot["all"], 1)

    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "regions": int(len(rows)),
        "tokens": tot,
        "d_sae": int(cfg.d_sae),
        "average_k": int(cfg.average_k),
        "inference_threshold": float(model.inference_threshold),
        "mean_l0_under_gate": float(mean_l0),
        "dead_under_gate": dead_gate,
        "dead_under_gate_frac": dead_gate / cfg.d_sae,
        "near_dead_under_gate": near,
        "dead_during_training_snapshot": dead_train,
        "dead_during_training_frac": dead_train / cfg.d_sae,
        "features_only_real": only_real,
        "features_only_shuffled": only_shuf,
        "features_both_labels": both,
    }

    stem = args.out
    stem.parent.mkdir(parents=True, exist_ok=True)
    per_feature = pd.DataFrame({
        "feature": np.arange(cfg.d_sae),
        "count": counts,
        "firing_rate": rate,
        "count_real": counts_real,
        "count_shuffled": counts_shuf,
        "rate_real": rate_real,
        "rate_shuffled": rate_shuf,
        "real_minus_shuffled": rate_real - rate_shuf,
        "tokens_since_active": tsa,
    })
    per_feature.to_csv(f"{stem}_per_feature.csv", index=False)
    with open(f"{stem}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 64)
    print(f"  d_sae ................ {cfg.d_sae:,}")
    print(f"  mean L0 under gate ... {mean_l0:.1f}  (training average_k={cfg.average_k})")
    print(f"  DEAD under gate ...... {dead_gate:,}  ({dead_gate / cfg.d_sae:.1%})   "
          f"never fire on any token")
    print(f"  near-dead (rate<..) .. {near}")
    print(f"  dead in training snap  {dead_train:,}  ({dead_train / cfg.d_sae:.1%})")
    print(f"  live & useful ........ {cfg.d_sae - dead_gate:,}")
    print("  --- for CFS (real vs shuffled) ---")
    print(f"  fire only on REAL .... {only_real:,}")
    print(f"  fire only on SHUFFLED  {only_shuf:,}")
    print(f"  fire on both ......... {both:,}")
    print("\n  Firing-rate histogram (log10, active features only):")
    print(ascii_histogram(rate[rate > 0]))
    print("=" * 64)
    print(f"\nWrote {stem}_per_feature.csv and {stem}_summary.json")


if __name__ == "__main__":
    main()
