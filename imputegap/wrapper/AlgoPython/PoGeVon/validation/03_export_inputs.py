import argparse
import os
import sys

import numpy as np
import yaml

REPO = os.path.expanduser(os.environ.get("POGEVON_REPO", "~/pogevon-original/PoGeVon"))
sys.path.insert(0, REPO)
os.chdir(REPO)

from lib.data.datamodule import SpatioTemporalDataModule  # noqa: E402
from lib.data.imputation_dataset import GraphImputationDataset  # noqa: E402
from lib.utils import parser_utils  # noqa: E402
from run_imputation import get_dataset  # noqa: E402

DATASETS = ["air36", "PEMS04", "PEMS07", "PEMS11"]


def without_missing(adj_label, mask):
    m = mask.astype(np.float32)
    return adj_label * m[:, :, None] * m[:, None, :]


def export(name, out_dir):
    with open(f"config/pogevon/{'air36' if name == 'air36' else 'pems'}.yaml") as f:
        config = yaml.safe_load(f)
    args = argparse.Namespace(**{**config, "subdataset_name": name, "in_sample": False, "val_len": 0.1, "test_len": 0.2})


    dataset = get_dataset(args, args.dataset_name)
    torch_dataset = GraphImputationDataset(*dataset.numpy(return_idx=True), mask=dataset.training_mask,
                                           eval_mask=dataset.eval_mask, window=args.window, stride=1,
                                           adjs=dataset.adjs, positions=dataset.positions, adj_label=dataset.adj_label)
    split = parser_utils.filter_function_args(args, dataset.splitter, return_dict=True)
    train_idx, val_idx, test_idx = dataset.splitter(torch_dataset, **split)
    dm = SpatioTemporalDataModule(torch_dataset, train_idxs=train_idx, val_idxs=val_idx, test_idxs=test_idx,
                                  scale=True, scaling_axis=args.scaling_axis)
    dm.setup()
    if name == "air36":
        torch_dataset.mask[dm.train_slice] |= torch_dataset.eval_mask[dm.train_slice]

    adjs, adj_label = np.asarray(dataset.adjs, np.float32), np.asarray(dataset.adj_label, np.float32)
    mask = torch_dataset.mask.numpy()[..., 0].astype(bool)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(
        path,
        data=torch_dataset.data.numpy()[..., 0],                        
        mask=mask,                                                      
        eval_mask=torch_dataset.eval_mask.numpy()[..., 0].astype(bool),  
        adjs=adjs, adj_label=adj_label, pos=np.asarray(dataset.positions, np.float32),
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        mean=float(torch_dataset.scaler.bias.reshape(-1)[0]), std=float(torch_dataset.scaler.scale.reshape(-1)[0]),
        window=args.window, epochs=args.epochs, batch_size=args.batch_size, samples_per_epoch=args.samples_per_epoch)

    T, N = mask.shape
    print(f"{name}: T={T} N={N} anchors={dataset.positions.shape[-1]} "
          f"windows train/val/test={len(train_idx)}/{len(val_idx)}/{len(test_idx)}\n  -> {path}")

   
    observed = np.asarray(dataset.mask).astype(bool)
    training = np.asarray(dataset.training_mask).astype(bool)
    print(f"  graph rule, using all observed values: {np.isclose(adjs, without_missing(adj_label, observed)).mean():.2%} equal")
    print(f"  graph rule, using the training mask:   {np.isclose(adjs, without_missing(adj_label, training)).mean():.2%} equal")
    print(f"  no edges removed at all:               {np.isclose(adjs, adj_label).mean():.2%} equal")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="all", choices=DATASETS + ["all"])
    p.add_argument("--out-dir", default=os.path.expanduser("~/pogevon-original/validation/exported"))
    a = p.parse_args()
    for name in (DATASETS if a.dataset == "all" else [a.dataset]):
        export(name, a.out_dir)
