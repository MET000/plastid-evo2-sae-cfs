#!/usr/bin/env python3
"""Locate CFS-selected SAE features in a validation plastome and extract motifs.

Given a trained BatchTopK SAE, its CFS-selected feature ids, the sliced Evo2
activations of a held-out genome (e.g. Arabidopsis NC_000932), and that genome's
FASTA, this script:

  1. encodes each region's tokens with the SAE fixed-threshold encoder
     (the canonical BatchTopKSAE.encode_threshold, identical to training);
  2. finds, per selected feature, the token positions whose code >= threshold;
  3. maps each firing token to its nucleotide in GENE orientation -- the same
     orientation the region matrix was stored in (minus-strand regions were
     row-flipped at slicing, so gene_seq = revcomp(genome[row_start:row_end]));
  4. extracts a sequence window anchored on the firing token and, per feature,
     builds a position frequency matrix (PFM) + consensus + information content,
     plus a k-mer enrichment against the background of all region positions.

Because Evo2 is causal (a token integrates upstream context), the informative
sequence usually lies AT or UPSTREAM of the firing token; the default window is
asymmetric (more upstream than downstream). Tune with --upstream/--downstream.

The biological contrast here is real vs dinucleotide-shuffled sequence, so these
are *candidate* cis-regulatory motifs, not validated CREs.

Outputs (<out> prefix):
  <out>_hits.csv            one row per (feature, firing token): coords + window
  <out>_feature_motifs.txt  per-feature consensus, PFM, information content
  <out>_pfm.json            per-feature PFM (counts) for downstream tools
  <out>_kmer_enrichment.csv per-feature enriched k-mers vs background
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_batchtopk_sae_resample import BatchTopKSAE, ModelConfig  # noqa: E402

BASES = ("A", "C", "G", "T")
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="Trained SAE last.pt.")
    p.add_argument("--h5", type=Path, required=True, help="Validation genome sliced activations HDF5.")
    p.add_argument("--index", type=Path, required=True, help="Its regions_index.csv.")
    p.add_argument("--genome-fasta", type=Path, required=True, help="Genome FASTA (indexed by genome_id / first header token).")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--features", type=int, nargs="+", help="Explicit selected feature ids.")
    group.add_argument("--cfs-summary", type=Path, help="cfs_summary.json to read selected_feature_ids from.")
    p.add_argument("--upstream", type=int, default=12, help="Bases kept 5' (upstream, gene orientation) of the firing token.")
    p.add_argument("--downstream", type=int, default=3, help="Bases kept 3' (downstream) of the firing token.")
    p.add_argument("--min-activation", type=float, default=None, help="Firing threshold; defaults to the SAE inference threshold.")
    p.add_argument("--kmer", type=int, default=6, help="k for k-mer enrichment.")
    p.add_argument("--top-kmers", type=int, default=10, help="Enriched k-mers reported per feature.")
    p.add_argument("--device", default=None, help="cuda / cpu; auto if omitted.")
    p.add_argument("--out", type=Path, required=True, help="Output path prefix.")
    return p.parse_args()


def load_model(path: Path, device: torch.device) -> BatchTopKSAE:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = BatchTopKSAE(ModelConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    if not bool(model.threshold_initialized):
        raise RuntimeError("Checkpoint has no inference threshold.")
    return model


def load_genome(path: Path) -> dict[str, str]:
    genomes: dict[str, list[str]] = {}
    current = None
    with path.open() as fh:
        for line in fh:
            if line.startswith(">"):
                current = line[1:].split()[0]
                genomes[current] = []
            elif current is not None:
                genomes[current].append(line.strip())
    return {k: "".join(v).upper() for k, v in genomes.items()}


def read_index(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty index: {path}")
    return rows


def gene_oriented_sequence(genome: str, row_start: int, row_end: int, is_rev: bool) -> str:
    seg = genome[row_start:row_end]
    return revcomp(seg) if is_rev else seg


def selected_features(args: argparse.Namespace) -> list[int]:
    if args.features is not None:
        return list(dict.fromkeys(args.features))
    data = json.loads(args.cfs_summary.read_text())
    ids = data.get("selected_feature_ids")
    if not ids:
        raise ValueError(f"No selected_feature_ids in {args.cfs_summary}")
    return list(dict.fromkeys(int(i) for i in ids))


def main() -> None:
    args = parse_args()
    if args.upstream < 0 or args.downstream < 0:
        raise ValueError("--upstream/--downstream must be >= 0")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.checkpoint, device)
    threshold = float(args.min_activation if args.min_activation is not None else model.inference_threshold.item())
    feats = selected_features(args)
    if min(feats) < 0 or max(feats) >= model.config.d_sae:
        raise ValueError(f"Feature id out of range for this SAE [0, {model.config.d_sae}): {feats}")
    feats_tensor = torch.tensor(feats, dtype=torch.long, device=device)
    win_len = args.upstream + 1 + args.downstream

    genomes = load_genome(args.genome_fasta)
    rows = read_index(args.index)

    # Per-feature accumulators.
    pfm = {f: np.zeros((win_len, 4), dtype=np.int64) for f in feats}
    fg_kmers = {f: Counter() for f in feats}
    fg_kmer_total = {f: 0 for f in feats}
    bg_kmers: Counter = Counter()
    bg_kmer_total = 0
    hits: list[dict] = []
    base_to_col = {b: i for i, b in enumerate(BASES)}

    with h5py.File(args.h5, "r") as h5:
        for row in rows:
            key = row["h5_key"]
            if key not in h5:
                raise KeyError(f"HDF5 missing {key}")
            gid = row["genome_id"]
            if gid not in genomes:
                raise KeyError(f"Genome id {gid!r} not in FASTA (headers: {list(genomes)[:3]}...)")
            row_start, row_end = int(row["row_start"]), int(row["row_end"])
            is_rev = str(row.get("is_rev", "")).lower() == "true"
            seq = gene_oriented_sequence(genomes[gid], row_start, row_end, is_rev)

            matrix = np.asarray(h5[key], dtype=np.float32)
            if matrix.shape[0] != len(seq):
                raise ValueError(f"{key}: {matrix.shape[0]} tokens but {len(seq)} nucleotides; coord mismatch.")

            # background k-mers over every position of this region.
            for i in range(len(seq) - args.kmer + 1):
                kmer = seq[i:i + args.kmer]
                if set(kmer) <= set(BASES):
                    bg_kmers[kmer] += 1
                    bg_kmer_total += 1

            with torch.inference_mode():
                x = torch.from_numpy(matrix).to(device)
                codes = model.encode_threshold(x)[:, feats_tensor]  # [tokens, n_feat]
            codes_np = codes.float().cpu().numpy()

            for local_f, feature_id in enumerate(feats):
                offsets = np.nonzero(codes_np[:, local_f] >= threshold)[0]
                for off in offsets.tolist():
                    lo, hi = off - args.upstream, off + args.downstream + 1
                    window = "".join(
                        seq[p] if 0 <= p < len(seq) else "N" for p in range(lo, hi)
                    )
                    for col, base in enumerate(window):
                        j = base_to_col.get(base)
                        if j is not None:
                            pfm[feature_id][col, j] += 1
                    for i in range(len(window) - args.kmer + 1):
                        kmer = window[i:i + args.kmer]
                        if set(kmer) <= set(BASES):
                            fg_kmers[feature_id][kmer] += 1
                            fg_kmer_total[feature_id] += 1
                    genome_pos = (row_end - 1 - off) if is_rev else (row_start + off)
                    hits.append({
                        "feature_id": feature_id,
                        "h5_key": key,
                        "gene_name": row.get("gene_name", ""),
                        "strand": row.get("strand", ""),
                        "is_rev": is_rev,
                        "token_offset": off,
                        "activation": float(codes_np[off, local_f]),
                        "genome_position_0based": genome_pos,
                        "window_gene_orientation": window,
                    })

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # ---- hits table ----
    with (Path(f"{args.out}_hits.csv")).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hits[0].keys()) if hits else ["feature_id"])
        w.writeheader()
        w.writerows(hits)

    # ---- PFM json + human-readable motifs ----
    pfm_out = {}
    bg_freq = np.array([0.25, 0.25, 0.25, 0.25])
    with (Path(f"{args.out}_feature_motifs.txt")).open("w") as fh:
        for feature_id in feats:
            counts = pfm[feature_id]
            n_hits = int(counts[args.upstream].sum()) if counts.size else 0
            pfm_out[str(feature_id)] = {"bases": list(BASES), "counts": counts.tolist(),
                                        "n_hits": n_hits, "upstream": args.upstream, "downstream": args.downstream}
            fh.write(f"# feature {feature_id}  hits={n_hits}\n")
            if n_hits == 0:
                fh.write("  (no firing tokens)\n\n")
                continue
            # Per-column info content; columns with no real base (all-N edge
            # padding) carry no information and must not report spurious bits.
            col_tot = counts.sum(axis=1)
            ic = np.zeros(win_len)
            consensus_chars = []
            for c in range(win_len):
                if col_tot[c] == 0:
                    consensus_chars.append("N")
                    continue
                p = counts[c] / col_tot[c]
                consensus_chars.append(BASES[int(counts[c].argmax())])
                nz = p > 0
                ic[c] = float(np.sum(p[nz] * np.log2(p[nz] / bg_freq[nz])))
            consensus = "".join(consensus_chars)
            anchor = "".join("^" if p == args.upstream else " " for p in range(win_len))
            fh.write(f"  consensus : {consensus}\n")
            fh.write(f"  anchor    : {anchor}   (^ = firing token)\n")
            fh.write(f"  info(bits): {' '.join(f'{v:.1f}' for v in ic)}\n")
            for col, base in enumerate(BASES):
                fh.write(f"    {base}: {' '.join(f'{v:4d}' for v in counts[:, col])}\n")
            fh.write("\n")
    Path(f"{args.out}_pfm.json").write_text(json.dumps(pfm_out, indent=2))

    # ---- k-mer enrichment ----
    bg_rate = {k: c / max(bg_kmer_total, 1) for k, c in bg_kmers.items()}
    with (Path(f"{args.out}_kmer_enrichment.csv")).open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature_id", "kmer", "fg_count", "fg_rate", "bg_rate", "log2_enrichment"])
        pseudo = 1.0 / max(bg_kmer_total, 1)
        for feature_id in feats:
            total = fg_kmer_total[feature_id]
            scored = []
            for kmer, c in fg_kmers[feature_id].items():
                fg_rate = c / max(total, 1)
                enr = np.log2((fg_rate + pseudo) / (bg_rate.get(kmer, 0.0) + pseudo))
                scored.append((enr, kmer, c, fg_rate))
            scored.sort(reverse=True)
            for enr, kmer, c, fg_rate in scored[: args.top_kmers]:
                w.writerow([feature_id, kmer, c, f"{fg_rate:.5f}", f"{bg_rate.get(kmer, 0.0):.5f}", f"{enr:.3f}"])

    n_fire = sum(1 for f in feats if int(pfm[f][args.upstream].sum()) > 0)
    print(f"Features: {len(feats)}  ({n_fire} fired at least once)")
    print(f"Total hits: {len(hits)}  |  threshold={threshold:.4f}  |  window={args.upstream}+1+{args.downstream}")
    print(f"Wrote: {args.out}_hits.csv, _feature_motifs.txt, _pfm.json, _kmer_enrichment.csv")


if __name__ == "__main__":
    main()
