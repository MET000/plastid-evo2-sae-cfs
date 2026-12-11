#!/bin/bash
###############################################################################
# Jean Zay (IDRIS) - Contrastive Feature Search (CFS) with the trained SAE.
#
# Two runs were made with the same checkpoint and accession split:
#   sbatch --export=ALL,SCORE=ratio      run_cfs.slurm   -> cfs_ratio
#   sbatch --export=ALL,SCORE=difference run_cfs.slurm   -> cfs_diff
# The ratio run provides the 20 features used for Arabidopsis.
# Other options keep their defaults: --min-active-tokens 25,
# --selection-fraction 0.5, --seed 42, --ratio-pseudocount 1e-4,
# --dtype float32, --batch-size 8192.
# Single H100 GPU, same Singularity image as the SAE training.
###############################################################################

#SBATCH --job-name=cfs_batchtopk
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --output=logs/cfs_%j.out
#SBATCH --error=logs/cfs_%j.err
#SBATCH --account=YOUR_PROJECT@h100
#SBATCH --constraint=h100
#SBATCH --partition=gpu_p6

set -euo pipefail

SCORE=${SCORE:-ratio}
case "$SCORE" in
  ratio)      OUT_NAME=cfs_ratio ;;
  difference) OUT_NAME=cfs_diff ;;
  *) echo "SCORE must be 'ratio' or 'difference'" >&2; exit 1 ;;
esac

# ============================================================================
# EDIT THESE PATHS
# ============================================================================
SRC_DIR=$HOME/plastid-evo2-sae-cfs/src
H5=$WORK/results_sliced_2000_bis/intergenic_embeddings_lzf.h5
RUN_DIR=$WORK/SAE_outputs/batchtopk_v2       # holds last.pt and region_splits.csv
SIF=$WORK/bionemo.sif
# ============================================================================

mkdir -p logs
module purge
module load singularity

# Read the activations from the job-local scratch rather than the shared filesystem.
cp "$H5" "$JOBSCRATCH/emb.h5"

echo "[slurm] job=$SLURM_JOB_ID node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES score=$SCORE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

singularity exec --nv \
  --bind $WORK:$WORK:rw \
  --bind $JOBSCRATCH:$JOBSCRATCH:ro \
  --env MPLCONFIGDIR=/tmp/matplotlib \
  --env HF_HOME=/tmp/huggingface \
  "$SIF" \
  python "$SRC_DIR/cfs_batchtopk.py" \
    --h5 "$JOBSCRATCH/emb.h5" \
    --index "$RUN_DIR/region_splits.csv" \
    --checkpoint "$RUN_DIR/last.pt" \
    --output-dir "$RUN_DIR/$OUT_NAME" \
    --data-split cfs \
    --group-column accession \
    --score "$SCORE" \
    --top-k 20 \
    --write-token-hits \
    --reverse-complemented-h5

echo "[slurm] done."
