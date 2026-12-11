# Contrastive feature search on Evo 2 activations of plastid 5′ intergenic regions

Code and result files for the sparse autoencoder (SAE) and contrastive feature search (CFS) part of my Master's thesis (M2 Health Data Science, Université Paris-Saclay, 2025–2026):
*Caractérisation contrastive des régions intergéniques plastidiales par l'analyse parcimonieuse des représentations d'Evo 2 : vers l'identification d'éléments cis-régulateurs candidats*. Hamza Mezgouria.

## What it does

Natural plastid intergenic regions located upstream of the 5′ end of genes (40–300 nt) are compared with shuffled controls that keep their length and dinucleotide counts. Both are analysed in the context of their complete plastome by the frozen Evo 2 7B model, layer 26, which gives one 4,096-dimensional vector per nucleotide.

1. A BatchTopK sparse autoencoder (8,192 features, average k = 64) is trained on the natural regions only, without class labels.
2. CFS ranks the SAE features by how much more they fire in natural regions than in shuffled controls, either by the difference of mean activations or by the log2 ratio of activation frequencies. The ratio criterion is an extension introduced in this work.
3. The 20 features selected by the frequency ratio are applied, frozen, to the plastome of *Arabidopsis thaliana* (NC_000932), which took no part in training or selection.

## Main results

- SAE, last checkpoint after 6 epochs: fraction of variance unexplained 0.432 on training batches. At the fixed inference threshold τ = 0.505264, 7,792 of the 8,192 features fire at least once on the CFS partition.
- CFS with the frequency-ratio ranking (coverage aggregation, threshold 0.151515): AUROC 0.9956, AP 0.9952, F1 0.9728 on 99 held-out accessions. With the mean-difference ranking: AUROC 0.9946, AP 0.9936, F1 0.9687.
- These 99 accessions were never used to rank features, choose the aggregation or set the thresholds, but they were used to choose between the two rankings. They form an internal validation set, not a fully independent test set.
- rbcL locus of *A. thaliana*: 9 activation positions in the 300 nt upstream of rbcL, grouped in 5 zones, 3 of which overlap documented regulatory landmarks (CTP2-like promoter motif, CP29A binding site and proposed MRL1 target, Shine–Dalgarno-like motif). This is positional concordance, not functional validation.

The contrast is natural versus shuffled sequence. Selected features are candidates associated with the native organisation of intergenic regions, not validated cis-regulatory elements.

## Scope of this repository

This repository contains only the SAE and CFS part of the project, starting from the Evo 2 activations. The upstream steps described in the thesis were carried out but are not included: plastome download and re-annotation, extraction of the 5′ intergenic regions, uShuffle controls with iterative BLASTn filtering, taxonomic sampling, reconstruction of the control genomes and activation extraction with NVIDIA BioNeMo. The activation files (about 19 million vectors of dimension 4,096) and the SAE checkpoint are too large for GitHub and are not included either.

## From the thesis to the code

| Thesis | Script | File in this repository |
|---|---|---|
| Table 2, accession split | `src/train_batchtopk_sae_resample.py` | `results/region_splits.csv` |
| Table 3, SAE training | `src/train_batchtopk_sae_resample.py`, `slurm/run_sae.slurm` | `results/sae/training_config.json`, `results/sae/metrics.csv` |
| Table 4, dictionary usage | `src/diagnose_dead_features.py`, `slurm/run_diagnose.slurm` | `results/sae/dead_report_summary.json` |
| Table 5 and selected features | `src/cfs_batchtopk.py`, `slurm/run_cfs.slurm` | `results/cfs_ratio/`, `results/cfs_diff/` |
| Figure 7, rbcL case study | `src/cfs_motifs.py` | `results/arabidopsis/nc000932_hits.csv` (rows `rbcL_5UTR`) |
| Frozen region-level inference on *A. thaliana* (not reported in the thesis) | `src/predict_arabidopsis_cre.py` | none |

In each `cfs_summary.json`, `selected_feature_ids` lists the 20 features, and `evaluation_region_metrics` and `evaluation_operating_metrics` give the held-out scores. `cfs_feature_evaluation.csv` gives the per-feature statistics on the held-out accessions.

## Reproducibility

- Seed 42 for the 80/20 accession split, the selection/validation split and SAE training.
- Every split is made by accession: a natural region and its shuffled control always fall in the same partition, and no accession is shared between SAE training (796 accessions, 67,121 natural regions, 15,203,562 vectors), CFS selection (100 accessions) and CFS validation (99 accessions).
- At inference the SAE uses a fixed threshold stored in the checkpoint, so the codes of a nucleotide do not depend on the other vectors in the batch.
- `cfs_group_split.csv` gives the selection or validation assignment of every accession.

## Input format

The scripts read two files produced by the extraction step:

- an HDF5 file with one dataset per region, of shape `[region_length, 4096]`, under the key `<genome_id>/<gene>_5UTR` (for example `NC_008325_1/rpl23_5UTR`). The genome suffix `_1` marks the natural genome and `_0` the control genome. Rows follow the transcriptional orientation of the gene: for genes on the minus strand, the rows taken from the forward-strand pass are reversed, and regions crossing the origin of the circular plastome are concatenated from the end and the start of the sequence;
- a CSV index with the columns `h5_key, genome_id, accession, label, gene_name, strand, is_rev, is_wrap, row_start, row_end, region_len, hidden_dim`, where `label` is 1 for natural and 0 for shuffled regions. `results/region_splits.csv` is this index with an added `split` column (`train` or `cfs`).

## Environment

All SAE, diagnostic and CFS jobs ran on the Jean Zay supercomputer (IDRIS), inside a Singularity image built from `nvcr.io/nvidia/clara/bionemo-framework:2.7.1` (Python 3.12.3, PyTorch 2.8.0a0 from NGC 25.06, CUDA 12.9):

```bash
singularity build bionemo.sif docker://nvcr.io/nvidia/clara/bionemo-framework:2.7.1
```

SAE training and CFS each used one H100 80 GB GPU. The diagnostic SLURM file requests one V100. The activations were extracted with BioNeMo on four H100 GPUs. Outside the container, `requirements.txt` lists the packages the scripts import.

## Usage

Edit the account and the paths at the top of each SLURM file, then:

```bash
sbatch slurm/run_sae.slurm
sbatch slurm/run_diagnose.slurm
sbatch --export=ALL,SCORE=ratio slurm/run_cfs.slurm
sbatch --export=ALL,SCORE=difference slurm/run_cfs.slurm
```

For *A. thaliana*, with activations extracted with the same model, layer and slicing:

```bash
python src/cfs_motifs.py --checkpoint last.pt --h5 arabidopsis.h5 --index arabidopsis_index.csv \
    --genome-fasta NC_000932.fasta --cfs-summary results/cfs_ratio/cfs_summary.json --out nc000932

python src/predict_arabidopsis_cre.py --checkpoint last.pt --h5 arabidopsis.h5 --index arabidopsis_index.csv \
    --cfs-summary results/cfs_ratio/cfs_summary.json --output-dir arabidopsis_predictions \
    --confirm-compatible-embeddings
```

`cfs_motifs.py` reports, for each selected feature, the nucleotides where it fires, with a 16-nt window (12 nt upstream, the anchor nucleotide, 3 nt downstream). The five scripts must stay in the same directory: `diagnose_dead_features.py` and `cfs_motifs.py` import the model class from `train_batchtopk_sae_resample.py`, and `predict_arabidopsis_cre.py` imports from `cfs_batchtopk.py`.

## Differences from the code as executed

- `diagnose_dead_features.py` and `cfs_motifs.py` originally imported the model class from `train_batchtopk_sae_fixed.py`, an earlier trainer without resampling. The import now points to `train_batchtopk_sae_resample.py`, whose `BatchTopKSAE` and `ModelConfig` are identical, with two resampling methods added. Nothing else changed in these scripts.
- `cfs_batchtopk.py` and `cfs_motifs.py`: Windows line endings converted to Unix.
- SLURM files: account and paths replaced by placeholders. `run_sae.slurm` was set back to the configuration of the reported run (it had later been edited for a k = 32 variant) and a missing line continuation was fixed. `run_cfs.slurm` takes the ranking criterion as a variable.
- Result files: cluster paths replaced by `$WORK` and `$JOBSCRATCH`. `metrics.csv` keeps only the six epochs of the reported run; an interrupted earlier attempt had appended duplicate rows for epochs 0 to 4.

## Funding

This internship was funded by the Precursor2 project of the INRAE DIGITBIO metaprogramme.

## License

No license has been chosen yet. Until then, all rights are reserved.
