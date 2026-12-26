import os
import sys

import numpy as np
import torch

REPO = os.environ.get("POGEVON_REPO", os.path.expanduser("~/Desktop/Master_Thesis/Imputation Algorithms/PoGeVon"))
sys.path.insert(0, REPO)
from lib.nn.models.pogevon import PoGeVon as Original
from imputegap.wrapper.AlgoPython.PoGeVon.lib.nn.models.pogevon import PoGeVon as Mine

B, T, N, K = 2, 24, 12, 3  #batch, time steps, nodes, anchors


def run(model, inputs):
    torch.manual_seed(0)  
    model.eval()
    with torch.no_grad():
        imputation, predictions, dists, adjs = model(**inputs)
    return {"final imputation": imputation, "intermediate predictions": predictions,
            "latent mean (forward)": dists[0].mean, "latent mean (backward)": dists[1].mean,
            "predicted graph (forward)": adjs[0], "predicted graph (backward)": adjs[1]}


rng = np.random.default_rng(0)
adj = np.triu(rng.random((N, N)), 1).astype(np.float32)
adj = adj + adj.T
params = dict(adj=adj, pos=rng.random((N, K)), anchors=np.arange(K), d_in=1, d_hidden=64, d_ff=64, ff_dropout=0.0, d_emb=16)

mask = torch.as_tensor(rng.random((B, T, N, 1)) > 0.3)
inputs = dict(x=torch.as_tensor(rng.standard_normal((B, T, N, 1)), dtype=torch.float32) * mask,
              mask=mask,
              adj=torch.as_tensor(adj).expand(B, T, N, N).clone(),
              pos=torch.as_tensor(rng.random((B, T, N, K)), dtype=torch.float32),
              timestamp=torch.arange(T, dtype=torch.float32).view(1, T, 1).repeat(B, 1, 1))

original, mine = Original(**params), Mine(**params)
a, b = original.state_dict(), mine.state_dict()
print(f"parameter names: authors {len(a)}, ImputeGAP version {len(b)}; "
      f"only in authors: {sorted(set(a) - set(b))}; only in ImputeGAP version: {sorted(set(b) - set(a))}")
original.load_state_dict(b)  # same weights in both models

worst = 0.0
out_original, out_mine = run(original, inputs), run(mine, inputs)
for name in out_mine:
    diff = float((out_original[name] - out_mine[name]).abs().max())
    worst = max(worst, diff)
    print(f"  {name}: max |diff| = {diff:.2e}")
print("RESULT:", "SAME model (identical outputs)" if worst < 1e-5 else "outputs DIFFER")
