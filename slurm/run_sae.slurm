#!/bin/bash
###############################################################################
# Jean Zay (IDRIS) - BatchTopK SAE training on Evo 2 layer-26 activations.
#
# Final SAE of the thesis: d_sae = 8192 (expansion x2), average k = 64,
# 6 epochs, AuxK + dead-feature resampling. Single H100 GPU.
# Runs inside a Singularity image built from
#   nvcr.io/nvidia/clara/bionemo-framework:2.7.1
#
# The accession-level 80/20 split is written to $OUTPUT_DIR/region_splits.csv
# (seed 42). It is identical to results/region_splits.csv; to reuse that file
# explicitly, add:  --split-manifest /path/to/results/region_splits.csv
###############################################################################

#SBATCH --job-name=sae_batchtopk
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=15:00:00
#SBATCH --output=logs/sae_%j.out
#SBATCH --error=logs/sae_%j.err
#SBATCH --account=YOUR_PROJECT@h100
#SBATCH --constraint=h100
#SBATCH --partition=gpu_p6

set -euo pipefail

# ============================================================================
# EDIT THESE PATHS
# ============================================================================
SRC_DIR=$HOME/plastid-evo2-sae-cfs/src
H5=$WORK/results_sliced_2000_bis/intergenic_embeddings_lzf.h5   # Evo 2 activations
INDEX=$WORK/results_sliced_2000_bis/regions_index.csv            # companion index
OUTPUT_DIR=$WORK/SAE_outputs/batchtopk_v2
SIF=$WORK/bionemo.sif
# ============================================================================

mkdir -p logs
module purge
module load singularity

echo "[slurm] job=$SLURM_JOB_ID node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

singularity exec --nv \
  --bind $WORK:$WORK:rw \
  --env MPLCONFIGDIR=/tmp/matplotlib \
  --env HF_HOME=/tmp/huggingface \
  "$SIF" \
  python "$SRC_DIR/train_batchtopk_sae_resample.py" \
    --h5 "$H5" \
    --index "$INDEX" \
    --output-dir "$OUTPUT_DIR" \
    --expansion-factor 2 \
    --average-k 64 \
    --batch-size 8192 \
    --epochs 6 \
    --aux-coef 0.0625 \
    --aux-k 512 \
    --dead-tokens-threshold 500000 \
    --resample-steps 300 \
    --resample-dead-threshold 1000000 \
    --resample-scale 0.2 \
    --resample-max-fraction 0.05 \
    --log-steps 100 \
    --seed 42

echo "[slurm] done. Checkpoint: $OUTPUT_DIR/last.pt"
