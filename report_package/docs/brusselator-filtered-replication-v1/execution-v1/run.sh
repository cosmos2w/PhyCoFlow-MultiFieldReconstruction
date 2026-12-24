#!/bin/bash
#SBATCH --job-name=phycoflow-br-filtered-v1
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
#SBATCH --output=/scratch/zituoc/phycoflow-scaleup.lG3n7e/br-filtered-replication-v1-%j.log
set -euo pipefail
exec /home/zituoc/PhyCoFlow/.venv/bin/python -u -c '
import hashlib, runpy, sys
from pathlib import Path
p = Path("/home/zituoc/PhyCoFlow/docs/brusselator-filtered-replication-v1/launch.py")
if hashlib.sha256(p.read_bytes()).hexdigest() != "2721bfb308ca93644f98302d8c15c185af33e5fdb65313a8a0b8e94a66602982":
    raise RuntimeError("replication launcher changed")
sys.argv = [str(p), "--release", "/home/zituoc/PhyCoFlow/docs/brusselator-filtered-replication-v1/execution-v1/release.json", "--release-sha256", "0f4787c979eff51c74eb78c64cd4fb16ca16d80f4024f3a18fba22d2c11eb675"]
runpy.run_path(str(p), run_name="__main__")
'
