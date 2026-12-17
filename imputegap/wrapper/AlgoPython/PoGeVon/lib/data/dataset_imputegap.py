import numpy as np
import torch 
from torch.utils.data import Dataset, DataLoader, RandomSampler


def build_graph(data, mask, sim_type="corr", thr=0.1):
    n = data.shape[1]
    if sim_type == "uniform":
        adj = np.ones((n, n), dtype=np.float32)
    elif sim_type == "corr":
        x = np.where(mask, data, np.nan)
        x = np.where(np.isnan(x), np.nanmean(x, axis=0, keepdims=True), x)
        adj = np.nan_to_num(np.corrcoef(x.T), nan=0.0)
        adj = np.maximum(adj, 0.0)
        adj[adj < thr] = 0.0
    else:
        raise ValueError(f"sim_type '{sim_type}' not available, use 'corr' or 'uniform'.")
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 0.0)
    return adj.astype(np.float32)


class ImputeGAPDataset(Dataset):
    def __init__(self, data, mask, eval_mask, adjs, pos, adj_label, label_mask, starts, seq_len):
        self.data = torch.as_tensor(data, dtype=torch.float32)[..., None]
        self.mask = torch.as_tensor(mask)[..., None]
        self.eval_mask = torch.as_tensor(eval_mask)[..., None]
        self.adjs = torch.as_tensor(adjs)
        self.pos = torch.as_tensor(pos)
        self.adj_label = torch.as_tensor(adj_label)
        self.label_mask = torch.as_tensor(label_mask)
        self.ts = torch.arange(len(data), dtype=torch.float32)[:, None]
        self.starts = list(starts)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = slice(self.starts[i], self.starts[i] + self.seq_len)
        mask = self.mask[s]
        return dict(x=self.data[s] * mask, y=self.data[s], mask=mask, eval_mask=self.eval_mask[s], adj=self.adjs[s],
                    pos=self.pos[s], adj_label=self.adj_label[s], label_mask=self.label_mask[s], timestamp=self.ts[s])