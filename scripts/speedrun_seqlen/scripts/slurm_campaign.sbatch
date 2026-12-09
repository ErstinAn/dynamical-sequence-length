#!/usr/bin/env bash
# Template: one exclusive 8x H200 node running one track's campaign.
#   sbatch --export=ALL,WORK=$WORK,LOCAL_CACHE=<node-local dir> scripts/slurm_campaign.sbatch t1
# Fill the FILL_ME lines (partition / account / qos / gres name) from `sinfo` and `sacctmgr show assoc user=$USER`.
#SBATCH --job-name=seqlen-campaign
#SBATCH --partition=FILL_ME_H200_PARTITION
#SBATCH --account=FILL_ME_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:FILL_ME_H200_GRES_NAME:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=FILL_ME_HOURS:00:00
#SBATCH --output=%x-%j.out
set -u
PKG=${PKG:-$SLURM_SUBMIT_DIR}
nvidia-smi -L; hostname
bash "$PKG/scripts/campaign.sh" "$1"
