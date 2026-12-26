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


def remove_missing_edges(adj, mask):
    #(N, N) graph + (T, N) mask -> (T, N, N)
    m = mask.astype(np.float32)
    return adj[None] * m[:, :, None] * m[:, None, :]


def get_positions(adjs, anchors, c=0.15, epsilon=1e-9, max_iters=100):
    T, N, _ = adjs.shape
    A = adjs / np.maximum(adjs.sum(axis=2, keepdims=True), 1.0)
    A = A.transpose(0, 2, 1)
    q = np.zeros((T, N, len(anchors)), dtype=np.float32)
    q[:, anchors, np.arange(len(anchors))] = 1.0
    x = q
    for _ in range(max_iters):
        new = (1 - c) * (A @ x)
        new = new + (1 - new.sum(axis=1, keepdims=True)) * q
        done = np.abs(new - x).sum(axis=1).max() <= epsilon
        x = new
        if done:
            break
    return x.astype(np.float32)


def window_starts(first, last, seq_len, stride):
    return range(first, max(first, last - seq_len) + 1, stride)


def get_dataloader(ts_m, seq_len, batch_size, stride=1, sim_type="corr", tr_ratio=0.7, val_len=0.1, p_noise=0.25,
                   samples_per_epoch=5120, num_workers=0, seed=56789, verbose=True):
    T, N = ts_m.shape
    rng = np.random.default_rng(seed)

    #masks
    ob_mask = ~np.isnan(ts_m)
    eval_mask = (rng.random(ts_m.shape) < p_noise) & ob_mask
    training_mask = ob_mask & ~eval_mask

    #split and scaling (training data only)
    train_end = int(round(T * tr_ratio))
    val_end = int(round(T * (tr_ratio + val_len)))
    train_vals = np.where(training_mask[:train_end], ts_m[:train_end], np.nan)
    mean = np.nanmean(train_vals, axis=0)
    std = np.nanstd(train_vals, axis=0)
    std[std == 0] = 1.0
    data = np.nan_to_num((ts_m - mean) / std, nan=0.0)

    #graphs and positions
    adj = build_graph(ts_m[:train_end], training_mask[:train_end], sim_type=sim_type)
    anchors = rng.choice(N, max(1, int(np.log2(N))), replace=False)
    adj_label = torch.as_tensor(adj).expand(T, N, N)

    train_adjs = remove_missing_edges(adj, training_mask)
    train_pos = get_positions(train_adjs, anchors)
    full_adjs = remove_missing_edges(adj, ob_mask)
    full_pos = get_positions(full_adjs, anchors)

    #loaders
    def make_dataset(starts, mask, adjs, pos):
        return ImputeGAPDataset(data, mask, eval_mask, adjs, pos, adj_label, mask, starts, seq_len)

    train_set = make_dataset(window_starts(0, train_end, seq_len, 1), training_mask, train_adjs, train_pos)
    valid_set = make_dataset(window_starts(train_end, val_end, seq_len, 1), training_mask, train_adjs, train_pos)
    test_set = make_dataset(window_starts(val_end, T, seq_len, 1), training_mask, train_adjs, train_pos)
    imputegap_set = make_dataset(range(0, T - seq_len + 1, stride), ob_mask, full_adjs, full_pos)

    sampler = RandomSampler(train_set, replacement=True, num_samples=samples_per_epoch)
    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler, drop_last=True, num_workers=num_workers)
    valid_loader = DataLoader(valid_set, batch_size=batch_size, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, num_workers=num_workers)
    imputegap_loader = DataLoader(imputegap_set, batch_size=batch_size, num_workers=num_workers)

    if verbose:
        print(f"\tdataset: {T} time steps, {N} nodes, {int((adj > 0).sum())} edges ({sim_type}), {len(anchors)} anchors")
        print(f"\t(TRAIN) {len(train_set)} | (VAL) {len(valid_set)} | (TEST) {len(test_set)} | (RECONSTRUCTION) {len(imputegap_set)} windows of size {seq_len}")

    graph = dict(adj=adj, pos=get_positions(adj[None], anchors)[0], anchors=anchors)
    scaler = dict(mean=torch.as_tensor(mean, dtype=torch.float32)[:, None],
                  std=torch.as_tensor(std, dtype=torch.float32)[:, None])
    return train_loader, valid_loader, test_loader, imputegap_loader, graph, scaler