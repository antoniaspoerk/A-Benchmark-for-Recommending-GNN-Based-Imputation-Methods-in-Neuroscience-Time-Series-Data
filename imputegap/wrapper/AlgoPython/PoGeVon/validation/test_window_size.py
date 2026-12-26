import numpy as np
from imputegap.wrapper.AlgoPython.PoGeVon.lib.data.dataset_imputegap import get_dataloader

T, N, seq_len = 300, 10, 24
data = np.arange(1, T * N + 1, dtype=float).reshape(T, N)   # row 1: 1-10, row 2: 11-20, row 3: 21-30 ...
ts_m = data.copy()
ts_m[50:60, 2] = np.nan

train, val, test, imp, graph, scaler = get_dataloader(ts_m, seq_len=seq_len, batch_size=8, stride=1, verbose=False)
batch = next(iter(train))
print("train window:", batch["x"].shape)                 # expected [8, 24, 10, 1]
print("imputegap window:", next(iter(imp))["x"].shape)  # expected [8, 24, 10, 1]
print("graph per time step:", batch["adj"].shape)       # expected [8, 24, 10, 10]
print("positions:", batch["pos"].shape)                 # expected [8, 24, 10, 3]