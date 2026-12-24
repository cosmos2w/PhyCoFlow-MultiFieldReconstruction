#!/bin/bash
#SBATCH --job-name=phycoflow-sampler-v1
#SBATCH --account=cnteef
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=125G
#SBATCH --time=08:00:00
#SBATCH --dependency=afterok:18104837
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --no-requeue
#SBATCH --chdir=/home/zituoc/PhyCoFlow/code/PhyCoFlow-MultiFieldReconstruction-main
#SBATCH --output=/scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator-sampler-v1-%j.log
set -euo pipefail
exec /home/zituoc/PhyCoFlow/.venv/bin/python -u -c '
import hashlib, runpy, sys
from pathlib import Path
p = Path("/home/zituoc/PhyCoFlow/docs/brusselator-sampler-alignment-v1/execution-v1/launch.py")
if hashlib.sha256(p.read_bytes()).hexdigest() != "9bc9b58728f0cbb608458a5334347c5d877188519e9af482921edef7936630c7":
    raise RuntimeError("sampler allocation launcher changed")
sys.argv[0] = str(p)
runpy.run_path(str(p), run_name="__main__")
' "$@"
