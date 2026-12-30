#!/bin/bash
# Run on the cluster login node: bash submit_all.sh
# 1. downloads the datasets  2. submits all jobs in the right order
set -e
ENV_ORIG=${ENV_ORIG:-pogevon-orig}   # environment of the original PoGeVon
ENV_MINE=${ENV_MINE:-thesis}         # environment of ImputeGAP
V=$(cd "$(dirname "$0")" && pwd)
REPO=~/pogevon-original/PoGeVon
export POGEVON_REPO=$REPO
GPU="--partition=GPU --gres=gpu:v100:1 --cpus-per-task=4 --mem=32G"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_MINE"
python -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('imputegap') else 'imputegap not found in this environment')"
conda activate "$ENV_ORIG"
python -c "import pytorch_lightning.metrics, tables"

# datasets
cd "$REPO"
if [ ! -e datasets/air_quality/small36.h5 ] || [ ! -e datasets/pems/PEMS04/data.npy ]; then
    [ -s archive.download ] || gdown 1kmY2MMlga1ryasGsAHXslKNI3F2l19IT -O archive.download
    mkdir -p unpacked datasets
    python -m zipfile -e archive.download unpacked 2>/dev/null || tar -xf archive.download -C unpacked
    air=$(find "$PWD/unpacked" -name small36.h5 -not -path "*__MACOSX*" | head -1)
    pems=$(find "$PWD/unpacked" -type d -name PEMS04 -not -path "*__MACOSX*" | head -1)
    if [ -z "$air" ] || [ -z "$pems" ]; then
        echo "Datasets not found in the archive. It contains:"; find unpacked | head -40; exit 1
    fi
    ln -sfn "$(dirname "$air")" datasets/air_quality
    ln -sfn "$(dirname "$pems")" datasets/pems
fi
python "$V/01_prepare_original.py" | tee check.txt
if grep -q MISSING check.txt; then echo "Files are missing, nothing submitted."; exit 1; fi

# jobs
cd ~/thesis
mkdir -p logs
LOG="--output=logs/%x_%j.out --error=logs/%x_%j.err"
export_job=$(sbatch --parsable $GPU $LOG --time=04:00:00 --job-name=pogevon_export --wrap "python $V/03_export_inputs.py")
AFTER="--dependency=afterok:${export_job%%;*} --kill-on-invalid-dep=yes"
sbatch $AFTER "$V/02_run_original.py"

conda activate "$ENV_MINE"
sbatch $GPU $LOG --time=01:00:00 --job-name=pogevon_tests --wrap "set -e; for f in test_window_size test_reconstruction 05_check_same_model 06_check_masking; do echo == \$f; python $V/\$f.py; done"
sbatch $AFTER "$V/04_run_imputegap_version.py"
squeue -u "$USER"
