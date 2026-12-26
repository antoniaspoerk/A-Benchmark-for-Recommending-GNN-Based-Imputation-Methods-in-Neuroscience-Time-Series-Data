#!/usr/bin/env python
#SBATCH --job-name=pogevon_mine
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
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from imputegap.wrapper.AlgoPython.PoGeVon import recovPoGeVon as mine
from imputegap.wrapper.AlgoPython.PoGeVon.lib.data.dataset_imputegap import ImputeGAPDataset
from imputegap.wrapper.AlgoPython.PoGeVon.lib.nn.models.pogevon import PoGeVon

DATASETS = ["air36", "PEMS04", "PEMS07", "PEMS11"]
SEEDS = [1, 2, 3]


def predict_series(model, loader, T, N, device):
    #average the overlapping windows
    total, count = np.zeros((T, N)), np.zeros((T, 1))
    model.eval()
    i = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            for window in mine.forward(model, batch)[0][..., 0].cpu().numpy():
                start = loader.dataset.starts[i]
                total[start:start + len(window)] += window
                count[start:start + len(window)] += 1
                i += 1
    return total / np.maximum(count, 1), count[:, 0] > 0


def main():
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS, default=DATASETS[task // len(SEEDS)])
    p.add_argument("--seed", type=int, default=SEEDS[task % len(SEEDS)])
    p.add_argument("--epochs", type=int, default=None, help="small number for a quick test")
    p.add_argument("--samples", type=int, default=None, help="small number for a quick test")
    p.add_argument("--exported", default=os.path.expanduser("~/pogevon-original/validation/exported"))
    p.add_argument("--results", default=os.path.expanduser("~/pogevon-original/validation/results"))
    a = p.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = dict(np.load(os.path.join(a.exported, f"{a.dataset}.npz")))
    T, N = d["data"].shape
    mean, std, window, batch_size = float(d["mean"]), float(d["std"]), int(d["window"]), int(d["batch_size"])
    epochs = a.epochs or int(d["epochs"])
    samples = a.samples or int(d["samples_per_epoch"])
    scaled = np.nan_to_num((d["data"] - mean) / std, nan=0.0)

    def dataset(split):
        return ImputeGAPDataset(scaled, d["mask"], d["eval_mask"], d["adjs"], d["pos"], d["adj_label"], d["mask"],
                                d[split].tolist(), window)

    train_set = dataset("train_idx")
    train_loader = DataLoader(train_set, batch_size=batch_size, drop_last=True,
                              sampler=RandomSampler(train_set, replacement=True, num_samples=samples))
    valid_loader = DataLoader(dataset("val_idx"), batch_size=batch_size)
    test_loader = DataLoader(dataset("test_idx"), batch_size=batch_size)
    print(f"dataset={a.dataset} seed={a.seed} device={device} T={T} N={N} epochs={epochs} "
          f"windows={len(train_set)}/{len(valid_loader.dataset)}/{len(test_loader.dataset)}", flush=True)

    model = PoGeVon(adj=d["adj_label"][0], pos=d["pos"][0], anchors=np.arange(d["pos"].shape[-1]), d_in=1, d_hidden=64,
                    d_ff=64, ff_dropout=0.0, d_emb=16).to(device)
    start = time.time()
    model = mine.train(model, train_loader, valid_loader, device, epochs=epochs, lr=0.001, patience=40, verbose=True)
    seconds = int(time.time() - start)

    pred, covered = predict_series(model, test_loader, T, N, device)
    m = d["eval_mask"] & covered[:, None]
    error, truth = (pred * std + mean - d["data"])[m], d["data"][m]
    mae, mse, mre = np.abs(error).mean(), (error ** 2).mean(), np.abs(error).sum() / np.abs(truth).sum()
    print(f"Test MAE: {mae:.4f}\nTest MSE: {mse:.4f}\nTest MRE: {mre:.4f}")

    os.makedirs(a.results, exist_ok=True)
    out = os.path.join(a.results, "imputegap.csv")
    new_file = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["dataset", "seed", "test_mae", "test_mse", "test_mre", "seconds"])
        writer.writerow([a.dataset, a.seed, f"{mae:.4f}", f"{mse:.4f}", f"{mre:.4f}", seconds])


if __name__ == "__main__":
    main()
