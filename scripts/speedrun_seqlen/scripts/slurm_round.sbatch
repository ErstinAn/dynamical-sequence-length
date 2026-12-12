#!/usr/bin/env bash
# Template: one round of experiment T2X on one exclusive 8x H100 SXM node (~2 h; ask for 3-4 h).
#   for K in 1 2 3 4 5 6 7 8; do
#     sbatch --export=ALL,WORK=$WORK,PKG=$PWD,LOCAL_CACHE=<node-local dir> scripts/slurm_round.sbatch $K
#   done
# Fill the FILL_ME lines (partition / account / qos / gres name) from `sinfo` and `sacctmgr show assoc user=$USER`.
#SBATCH --job-name=t2x-round
#SBATCH --partition=FILL_ME_H100_PARTITION
#SBATCH --account=FILL_ME_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:FILL_ME_H100_GRES_NAME:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=FILL_ME_HOURS:00:00
#SBATCH --output=/dev/null
set -u
PKG=${PKG:-$SLURM_SUBMIT_DIR}
K=$1
bash "$PKG/scripts/campaign.sh" round "$K" >> "$WORK/campaign_t2x_r$K.log" 2>&1
