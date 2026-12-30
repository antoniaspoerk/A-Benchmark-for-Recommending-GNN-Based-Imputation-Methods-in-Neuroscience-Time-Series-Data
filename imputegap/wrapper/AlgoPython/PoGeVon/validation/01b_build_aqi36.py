"""
Builds the AQI-36 graph files for the original PoGeVon, because the authors' dataset link no longer works.
Follows the paper (Section 4.1, Eq. 20):
    adjacency_label.npy  edge u-v at time t, if the stations are close AND their values at time t are similar
    adjacency.npy        the same graph, without the edges of missing stations
    position.npy         random-walk position of every station in adjacency.npy
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.expanduser("~/pogevon-original/PoGeVon")
SMALL36 = os.path.expanduser("~/.conda/envs/spin-orig/lib/python3.8/site-packages/tsl/.storage/AirQuality/small36.h5")
FOLDER = os.path.join(REPO, "datasets", "air_quality")
PAPER_EDGES = 341.57  # average number of edges per time step (Table 2)

sys.path.insert(0, REPO)
from lib.utils.utils import compute_mean, geographical_distance, thresholded_gaussian_kernel


def get_positions(adjs, anchors, c=0.15):
    # the authors' random walk (lib/nn/utils/rwr.py), for all time steps at once
    A = adjs / np.maximum(adjs.sum(axis=2, keepdims=True), 1.0)
    A = A.transpose(0, 2, 1)
    q = np.zeros(adjs.shape[:2] + (len(anchors),), dtype=np.float32)
    q[:, anchors, np.arange(len(anchors))] = 1.0
    x = q
    for _ in range(100):
        x = (1 - c) * (A @ x)
        x = x + (1 - x.sum(axis=1, keepdims=True)) * q
    return x.astype(np.float32)


# 1. measurements: link the file from the SPIN tests into the PoGeVon folder
os.makedirs(FOLDER, exist_ok=True)
path = os.path.join(FOLDER, "small36.h5")
if not os.path.exists(path):
    os.symlink(SMALL36, path)

df = pd.DataFrame(pd.read_hdf(path, "pm25"))
eval_mask = pd.DataFrame(pd.read_hdf(path, "eval_mask")).values.astype(bool)
stations = pd.DataFrame(pd.read_hdf(path, "stations"))
observed = ~np.isnan(df.values)
known = observed & ~eval_mask  # the test values are hidden
T, N = df.shape

# 2. which stations are close to each other (same as get_similarity in the authors' air_quality.py)
dist = geographical_distance(stations.loc[:, ["latitude", "longitude"]], to_rad=True).values
close = thresholded_gaussian_kernel(dist, theta=np.std(dist), threshold=0.1).astype(np.float32)
np.fill_diagonal(close, 0.0)
n_close = int((close > 0).sum())

# 3. which stations have similar values at time t
# the paper does not give sigma, so the cutoff is chosen to reach the number of edges in the paper
x = df.fillna(compute_mean(df)).values
x = ((x - x.mean()) / x.std()).astype(np.float32)
diff = np.abs(x[:, :, None] - x[:, None, :])
cutoff = np.quantile(diff[:, close > 0], min(1.0, PAPER_EDGES / n_close))
adj_label = (close[None] * (diff <= cutoff)).astype(np.float32)

# 4. remove the edges of missing stations, then calculate the positions
m = known.astype(np.float32)
adjs = adj_label * m[:, :, None] * m[:, None, :]
anchors = np.random.default_rng(0).choice(N, int(np.log2(N)), replace=False)
pos = get_positions(adjs, anchors)

np.save(os.path.join(FOLDER, "adjacency_label.npy"), adj_label)
np.save(os.path.join(FOLDER, "adjacency.npy"), adjs)
np.save(os.path.join(FOLDER, "position.npy"), pos)

edges = (adj_label > 0).sum()
o = observed.astype(np.float32)
left = ((adj_label * o[:, :, None] * o[:, None, :]) > 0).sum()
print(f"time steps: {T}, stations: {N}         (paper: 8759, 36)")
print(f"missing values: {1 - observed.mean():.2%}           (paper: 13.24%)")
print(f"edges between close stations: {n_close}")
print(f"edges per time step: {edges / T:.2f}       (paper: {PAPER_EDGES})")
print(f"removed edges: {1 - left / edges:.2%}            (paper: 28.06%)")
print(f"removed edges with test values: {1 - (adjs > 0).sum() / edges:.2%}")
print(f"NaN in the files: {np.isnan(adjs).any() or np.isnan(adj_label).any() or np.isnan(pos).any()}")
print(f"saved -> {FOLDER}")
