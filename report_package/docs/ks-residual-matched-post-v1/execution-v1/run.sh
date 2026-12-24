#!/bin/bash
#SBATCH --job-name=phycoflow-ks-post-v1
#SBATCH --account=cnteef
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=125G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/zituoc/PhyCoFlow/code/PhyCoFlow-MultiFieldReconstruction-main
#SBATCH --output=/scratch/zituoc/phycoflow-scaleup.lG3n7e/ks-matched-post-v1-%j.log
set -euo pipefail
exec /home/zituoc/PhyCoFlow/.venv/bin/python -u /home/zituoc/PhyCoFlow/docs/ks-residual-matched-post-v1/driver.py --release /home/zituoc/PhyCoFlow/docs/ks-residual-matched-post-v1/execution-v1/release.json --release-sha256 9f29466e397dbf39a26384e8b38a9e6174d3fa258323b44a21a1d1bd1f48dce4 "$@"
