#!/usr/bin/env python
#SBATCH --job-name=pogevon_orig
#SBATCH --partition=GPU
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --array=0-11%4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

import argparse
import csv
import os
import re
import subprocess
import sys
import time

import yaml

DATASETS = ["air36", "PEMS04", "PEMS07", "PEMS11"]
SEEDS = [1, 2, 3]
REPO = os.path.expanduser("~/pogevon-original/PoGeVon")
RESULTS = os.path.expanduser("~/pogevon-original/validation/results")


def dataset_and_seed():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if a.dataset is not None:
        return a.dataset, a.seed
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    return DATASETS[task // len(SEEDS)], SEEDS[task % len(SEEDS)]


def config_file(dataset, seed):
    if dataset == "air36":
        return os.path.join(REPO, "config/pogevon/air36.yaml")
    with open(os.path.join(REPO, "config/pogevon/pems.yaml")) as f:
        config = yaml.safe_load(f)
    config["subdataset_name"] = dataset
    path = os.path.join(RESULTS, f"config_{dataset}_seed{seed}.yaml")
    with open(path, "w") as f:
        yaml.dump(config, f)
    return path


def main():
    dataset, seed = dataset_and_seed()
    os.makedirs(RESULTS, exist_ok=True)
    log_path = os.path.join(RESULTS, f"original_{dataset}_seed{seed}.log")
    print(f"Original PoGeVon | dataset={dataset} seed={seed}", flush=True)

    # --gpu 0: the authors' default is GPU number 1, which does not exist on a node with one GPU
    command = [sys.executable, "run_imputation.py", "--config", config_file(dataset, seed), "--in-sample", "False",
               "--seed", str(seed), "--gpu", "0,"]
    start = time.time()
    with open(log_path, "w") as log:
        process = subprocess.Popen(command, cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        process.wait()
    seconds = int(time.time() - start)

    with open(log_path) as log:
        text = log.read().split("AGGREGATE BY MEAN")[-1]
    scores = []
    for metric in ["mae", "mse", "mre"]:
        found = re.findall(rf"^ {metric}: ([0-9.]+)", text, flags=re.MULTILINE)
        scores.append(found[-1] if found else "FAILED")

    out = os.path.join(RESULTS, "original.csv")
    new_file = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["dataset", "seed", "test_mae", "test_mse", "test_mre", "seconds"])
        writer.writerow([dataset, seed] + scores + [seconds])
    print(f"Done: {dataset} seed {seed} -> Test MAE {scores[0]} ({seconds} s)")
    sys.exit(1 if "FAILED" in scores else 0)


if __name__ == "__main__":
    main()
