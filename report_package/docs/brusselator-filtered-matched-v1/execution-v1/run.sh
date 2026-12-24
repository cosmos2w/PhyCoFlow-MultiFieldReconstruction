#!/bin/bash
#SBATCH --job-name=phycoflow-br-post-v1
#SBATCH --account=cnteef
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=125G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/zituoc/PhyCoFlow/code/PhyCoFlow-MultiFieldReconstruction-main
#SBATCH --output=/scratch/zituoc/phycoflow-scaleup.lG3n7e/br-filtered-matched-v1-%j.log
set -euo pipefail
exec /home/zituoc/PhyCoFlow/.venv/bin/python -u -m cases.filtered_matched.run --release /home/zituoc/PhyCoFlow/docs/brusselator-filtered-matched-v1/execution-v1/release.json --release-sha256 92b6c96001da847aa0175eac6d3e0f407eb1e9afc850697a54912ff369078ba6
