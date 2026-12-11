#!/bin/bash
###############################################################################
# Jean Zay (IDRIS) - dictionary-usage diagnostic for the trained SAE.
#
# Encodes the CFS partition (natural + shuffled regions) with the fixed
# inference threshold stored in the checkpoint and reports, per feature, how
# often it fires (results/sae/dead_report_summary.json).
# diagnose_dead_features.py imports the model class from
# train_batchtopk_sae_resample.py, which must sit in the same directory.
###############################################################################

#SBATCH --job-name=sae_diag
#SBATCH --account=YOUR_PROJECT@v100
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --qos=qos_gpu-dev
#SBATCH --output=logs/diag_%j.out
#SBATCH --error=logs/diag_%j.err

set -euo pipefail

# ============================================================================
# EDIT THESE PATHS
# ============================================================================
SRC_DIR=$HOME/plastid-evo2-sae-cfs/src
RUN_DIR=$WORK/SAE_outputs/batchtopk_v2                  # the trained run to diagnose
H5=$WORK/results_sliced_2000_bis/intergenic_embeddings.h5
SIF=$WORK/bionemo.sif
# ============================================================================

mkdir -p logs

srun singularity exec --nv \
  --bind $WORK:$WORK:rw \
  --env MPLCONFIGDIR=/tmp/matplotlib \
  --env HF_HOME=/tmp/huggingface \
  "$SIF" \
  python "$SRC_DIR/diagnose_dead_features.py" \
    --checkpoint "$RUN_DIR/last.pt" \
    --splits     "$RUN_DIR/region_splits.csv" \
    --h5         "$H5" \
    --split cfs \
    --out        "$RUN_DIR/dead_report"

echo "[slurm] diagnostic done -> $RUN_DIR/dead_report_summary.json"
