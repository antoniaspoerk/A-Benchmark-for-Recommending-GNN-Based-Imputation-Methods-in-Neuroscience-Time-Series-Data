"""
Masking test on a 1000 x 5 matrix, ImputeGAP version vs. original:

    Test 1  training mask      observed AND NOT held out
    Test 2  whitening          about 5 % of the known values are hidden in every training batch
    Test 3  evaluation masks   which values are missing and scored (table only)
    Test 4  loss               same weights + same batch -> same loss as the authors' training_step()
    Test 5  graph              missing channels have no edges
    Test 6  final output       recovPoGeVon() fills only missing values
"""
import os
import sys
import types

import numpy as np
import torch
import torchmetrics

REPO = os.environ.get("POGEVON_REPO", os.path.expanduser("~/Desktop/Master_Thesis/Imputation Algorithms/PoGeVon"))
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
T, N, WINDOW = 1000, 5, 24
PATTERNS = ["aligned", "disjoint", "mcar", "scattered", "overlap"]
RATE = 0.2


def load_original():
    import pytorch_lightning.utilities as utilities
    utilities.move_data_to_device = None
    decorators = types.ModuleType("pytorch_lightning.core.decorators")
    decorators.auto_move_data = lambda f: f
    metrics = types.ModuleType("pytorch_lightning.metrics")
    metrics.Metric, metrics.MetricCollection = torchmetrics.Metric, torchmetrics.MetricCollection
    sys.modules["pytorch_lightning.core.decorators"] = decorators
    sys.modules["pytorch_lightning.metrics"] = metrics
    sys.path.insert(0, REPO)


load_original()
from lib.datasets.pems import MissingValuesPems  
from lib.fillers.gvaefiller import GraphVAEFiller  
from lib.nn.utils.metric_base import MaskedMetric   
from lib.utils import sample_mask   
from imputegap.recovery.manager import TimeSeries   
from imputegap.tools import utils   
from imputegap.wrapper.AlgoPython.PoGeVon import recovPoGeVon as mine   
from imputegap.wrapper.AlgoPython.PoGeVon.lib.data.dataset_imputegap import get_dataloader      
from imputegap.wrapper.AlgoPython.PoGeVon.lib.nn.models.pogevon import PoGeVon         

lines, ok = [], {}


def say(text=""):
    print(text)
    lines.append(text)


def gap_stats(missing):
    lengths = []
    for col in missing.T:
        padded = np.concatenate([[0], col.astype(int), [0]])
        lengths.extend(np.flatnonzero(np.diff(padded) == -1) - np.flatnonzero(np.diff(padded) == 1))
    lengths = np.array(lengths) if lengths else np.array([0])
    return missing.mean(), int((lengths > 0).sum()), lengths.mean(), lengths.max(), int(missing.any(axis=0).sum())


def original_l1(y_hat, y, mask):
    metric = types.SimpleNamespace(metric_fn=lambda a, b: torch.abs(a - b), mask_nans=False, mask_inf=False)
    metric._check_mask = lambda m, val: MaskedMetric._check_mask(metric, m, val)
    total, count = MaskedMetric._compute_masked(metric, y_hat, y, mask.bool())
    return total / count


class SeededModel(torch.nn.Module):
    # same random numbers in every call, and remembers the mask it received
    def __init__(self, model):
        super().__init__()
        self.model, self.mask = model, None

    def forward(self, x, mask, adj, pos, timestamp):
        self.x, self.mask = x.clone(), mask.bool().clone()
        torch.manual_seed(0)
        return self.model(x, mask.bool(), adj, pos, timestamp)


def original_training_step(model, batch, whiten_prob):
    filler = GraphVAEFiller.__new__(GraphVAEFiller)
    torch.nn.Module.__init__(filler)
    filler.model, filler.loss_fn = model, original_l1
    filler.keep_prob, filler.tradeoff, filler.trimming, filler.scaled_target = 1 - whiten_prob, 1.0, (0, 0), True
    filler.train_metrics = types.SimpleNamespace(update=lambda *a: None)
    filler.log = filler.log_dict = lambda *a, **k: None
    data = {k: batch[k].clone() for k in ["x", "y", "adj", "pos", "adj_label", "timestamp"]}
    data["mask"], data["eval_mask"] = batch["mask"].byte(), batch["eval_mask"].byte()
    return filler.training_step((data, {}), 0)


# data
rng = np.random.default_rng(0)
t = np.arange(T)[:, None]
X = np.sin(2 * np.pi * t / 50 + 0.3 * np.arange(N)) + 0.1 * rng.standard_normal((T, N))
ts = TimeSeries()
ts.import_matrix(X)
patterns = {p: np.isnan(utils.config_contamination(ts, p, dataset_rate=RATE, series_rate=RATE, verbose=False)) for p in PATTERNS}
incomp = np.where(patterns["aligned"], np.nan, X)
observed = ~np.isnan(incomp)

train_loader, _, _, imputegap_loader, graph, _ = get_dataloader(incomp, seq_len=WINDOW, batch_size=32, verbose=False)
train_set = train_loader.dataset
train_mask = train_set.mask[..., 0].numpy()
eval_mask = train_set.eval_mask[..., 0].numpy()
batch = next(iter(train_loader))
torch.manual_seed(0)
model = SeededModel(PoGeVon(**graph, d_in=1, d_hidden=64, d_ff=64, ff_dropout=0.0, d_emb=16)).train()

say("PoGeVon masking: ImputeGAP version vs. authors' code\n")

# Test 1
obj = types.SimpleNamespace(mask=observed.astype("uint8"), eval_mask=eval_mask.astype("uint8"))
authors_mask = MissingValuesPems.training_mask.fget(obj).astype(bool)
ok["1 training mask"] = np.array_equal(authors_mask, train_mask)
say(f"Test 1  training mask identical: {ok['1 training mask']} ({train_mask.sum()} usable values)\n")

# Test 2
known = batch["mask"]
torch.manual_seed(1)
original_training_step(model, batch, mine.WHITEN_PROB)
x_authors, kept_authors = model.x, model.mask
captured = []
hook = model.register_forward_pre_hook(lambda m, args: captured.append((args[0].clone(), args[1].clone())))
state = {k: v.clone() for k, v in model.state_dict().items()}
mine.train(model, [batch], [batch], torch.device("cpu"), epochs=1, lr=0.001, patience=1, verbose=False)
hook.remove()
model.load_state_dict(state)
x_mine, kept_mine = captured[0]  # first call = the training step
hidden = lambda kept: (known & ~kept).sum().item() / known.sum().item()
no_unhide = not (kept_mine & ~known).any()
same_input = torch.equal(x_mine, x_authors)
ok["2 whitening"] = abs(hidden(kept_mine) - 0.05) < 0.01 and abs(hidden(kept_authors) - 0.05) < 0.01 and no_unhide and same_input
say(f"Test 2  hidden during training: original {hidden(kept_authors):.1%}, ImputeGAP version {hidden(kept_mine):.1%} (expected 5 %)")
say(f"        never un-hides missing values: {no_unhide}")
say(f"        model input x identical to the original: {same_input}\n")

# Test 3
masks = {"paper: point (25 % random)": sample_mask((T, N), p=0.0, p_noise=0.25, rng=np.random.default_rng(222)).astype(bool),
         "paper: block (faults 12-48 + 5 % points)": sample_mask((T, N), p=0.0015, p_noise=0.05, min_seq=12, max_seq=48,
                                                                 rng=np.random.default_rng(222)).astype(bool),
         "ImputeGAP version: internal hold-out (25 %)": eval_mask}
masks.update({f"ImputeGAP pattern: {p}": m for p, m in patterns.items()})
say(f"Test 3  {'mask':44s} {'rate':>6s} {'gaps':>5s} {'mean len':>9s} {'max':>5s} {'series':>7s}")
for name, m in masks.items():
    rate, gaps, mean_len, max_len, series = gap_stats(m)
    say(f"        {name:44s} {rate:6.1%} {gaps:5d} {mean_len:9.1f} {max_len:5d} {series:7d}")
say()

# Test 4
loss_authors = original_training_step(model, batch, whiten_prob=0.0).item()
loss_mine = mine.compute_loss(mine.forward(model, batch), batch).item()
ok["4 loss"] = abs(loss_authors - loss_mine) < 1e-4
say(f"Test 4  loss: original {loss_authors:.6f}, ImputeGAP version {loss_mine:.6f} -> identical: {ok['4 loss']}\n")

# Test 5
adjs, full_mask = imputegap_loader.dataset.adjs.numpy(), imputegap_loader.dataset.mask[..., 0].numpy()
no_edges = (adjs[~full_mask] == 0).all() and (adjs.transpose(0, 2, 1)[~full_mask] == 0).all()
row = np.flatnonzero(~full_mask.all(axis=1))[0]
ok["5 graph"] = bool(no_edges) and np.array_equal(full_mask, observed)
say(f"Test 5  missing channels have no edges: {no_edges} "
    f"(e.g. time step {row}: {(adjs[row] > 0).sum()} of {(graph['adj'] > 0).sum()} edges left)\n")

# Test 6
recov = mine.recovPoGeVon(incomp, epochs=1, batches_epoch=5, verbose=False)
ok["6 final output"] = np.array_equal(recov[observed], incomp[observed]) and not np.isnan(recov).any()
say(f"Test 6  missing values: {np.isnan(incomp).sum()} -> {np.isnan(recov).sum()} left; "
    f"known values unchanged: {np.array_equal(recov[observed], incomp[observed])}\n")

say("Summary")
for name, passed in ok.items():
    say(f"        Test {name:16s}: {'PASS' if passed else 'CHECK'}")
os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "masking_check.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
