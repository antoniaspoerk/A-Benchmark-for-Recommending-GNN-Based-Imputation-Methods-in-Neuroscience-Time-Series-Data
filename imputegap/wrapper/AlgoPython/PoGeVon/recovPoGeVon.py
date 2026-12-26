import copy
import datetime
import os

import numpy as np
import torch
from torch.distributions import Normal, kl_divergence

import imputegap.tools.utils as utils_imp
from imputegap.wrapper.AlgoPython.PoGeVon.lib.data.dataset_imputegap import get_dataloader
from imputegap.wrapper.AlgoPython.PoGeVon.lib.nn.models.pogevon import PoGeVon


WHITEN_PROB = 0.05
GRAD_CLIP = 5.0
PRED_WEIGHT = 1.0
GRAPH_WEIGHT = 0.01
KL_WEIGHT = 0.2


def masked_l1(y_hat, y, mask):
    mask = mask.float()
    return (torch.abs(y_hat - y) * mask).sum() / mask.sum().clamp(min=1)


def forward(model, batch):
    return model(batch["x"], batch["mask"], batch["adj"], batch["pos"], batch["timestamp"])


def compute_loss(outputs, batch):
    imputation, predictions, dists, adjs_pred = outputs
    target = batch["y"]
    known = batch["label_mask"]  # all training values, including whitened

    #final imputation
    loss = masked_l1(imputation, target, known[..., None])
    #4 intermediate predictions
    for pred in predictions:
        loss = loss + PRED_WEIGHT * masked_l1(pred, target, known[..., None])
    #predicted edges vs complete graph
    for adj_pred in adjs_pred:
        loss = loss + GRAPH_WEIGHT * torch.norm(adj_pred[known] - batch["adj_label"][known])
    #KL divergence (VAE)
    for dist in dists:
        normal = Normal(torch.zeros_like(dist.mean), torch.ones_like(dist.stddev))
        loss = loss + KL_WEIGHT * kl_divergence(dist, normal).mean()
    return loss


def evaluate(model, loader, device):
    model.eval()
    err, cnt = 0.0, 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            imputation = forward(model, batch)[0]
            m = batch["eval_mask"].float()
            err += (torch.abs(imputation - batch["y"]) * m).sum().item()
            cnt += m.sum().item()
    return err / cnt if cnt > 0 else float("nan")


def train(model, train_loader, valid_loader, device, epochs, lr, patience, verbose):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    best_val, best_state, wait = float("inf"), copy.deepcopy(model.state_dict()), 0

    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            # whitening: hide 5% more values, so the model learns to fill them
            keep = torch.rand(batch["mask"].shape, device=device) > WHITEN_PROB
            batch["mask"] = batch["mask"] & keep
            batch["x"] = batch["y"] * batch["mask"]

            loss = compute_loss(forward(model, batch), batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        val_mae = evaluate(model, valid_loader, device)
        if verbose:
            print(f"\tepoch {epoch + 1}/{epochs}  train_loss {np.mean(losses):.4f}  val_mae {val_mae:.4f}")
        if np.isnan(val_mae):
            best_state = copy.deepcopy(model.state_dict())
        elif val_mae < best_val:
            best_val, best_state, wait = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"\tearly stopping after epoch {epoch + 1}")
                break
    model.load_state_dict(best_state)
    return model


def reconstruct(model, imputegap_loader, scaler, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in imputegap_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds.append(forward(model, batch)[0][..., 0].cpu())
    preds = torch.cat(preds, 0)  # [windows, steps, nodes]
    return preds * scaler["std"][:, 0] + scaler["mean"][:, 0]


def prepare_deep_learning_params(incomp_data, seq_len, batch_size, sliding_windows, tr_ratio, verbose):
    error = False
    multivariate = sliding_windows == 0
    if seq_len == -1 or batch_size == -1:
        if multivariate:
            seq_len, batch_size = utils_imp.auto_seq_sample(matrix=incomp_data, tr_ratio=tr_ratio, verbose=verbose)
            sliding_windows = seq_len
        else:
            seq_len, batch_size = utils_imp.auto_seq_llms(data_x=incomp_data, goal="seq", subset=True, high_limit=50, verbose=verbose)
    if seq_len > len(incomp_data):
        print(f"(ERROR) The current seq_length {seq_len} is not adapted to the contaminated matrix {len(incomp_data)} !")
        error = True
    return multivariate, seq_len, batch_size, sliding_windows, error


def recovPoGeVon(incomp_data, seq_len=24, batch_size=32, epochs=300, sliding_windows=1, sim_type="corr", hidden_size=64,
                 d_emb=16, d_ff=64, lr=0.001, patience=40, batches_epoch=160, num_workers=0, tr_ratio=0.7, seed=42,
                 verbose=True):
    recov = np.copy(incomp_data)
    m_mask = np.isnan(incomp_data)
    multivariate, seq_len, batch_size, sliding_windows, error = prepare_deep_learning_params(
        incomp_data=incomp_data, seq_len=seq_len, batch_size=batch_size, sliding_windows=sliding_windows,
        tr_ratio=tr_ratio, verbose=verbose)
    if error:
        return incomp_data
    stride = seq_len if multivariate else sliding_windows
    _, val_len = utils_imp.sets_splitter_based_on_training(tr_ratio, verbose=verbose)


    T, N = incomp_data.shape
    pad = (-(T - seq_len)) % stride
    ts_m = np.vstack([incomp_data, np.full((pad, N), np.nan)])

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    logdir = os.path.join(here, "imputegap_assets/logs/pogevon/", f"{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{seed}")
    os.makedirs(logdir, exist_ok=True)

    if verbose:
        print(f"\n(IMPUTATION) PoGeVon\n\tMatrix: {T}, {N}\n\tseq_len: {seq_len}\n\tbatch_size: {batch_size}\n\tepochs: {epochs}\n\tsliding_windows: {stride}\n\tsim_type: {sim_type}\n\thidden_size: {hidden_size}\n\td_emb: {d_emb}\n\td_ff: {d_ff}\n\tlr: {lr}\n\tpatience: {patience}\n\tbatches_epoch: {batches_epoch}\n\tnum_workers: {num_workers}\n\ttr_ratio: {tr_ratio}\n\tdevice: {device}\n")
        print("pre-processing...")
    train_loader, valid_loader, test_loader, imputegap_loader, graph, scaler = get_dataloader(
        ts_m, seq_len=seq_len, batch_size=batch_size, stride=stride, sim_type=sim_type, tr_ratio=tr_ratio, val_len=val_len,
        samples_per_epoch=batches_epoch * batch_size, num_workers=num_workers, verbose=verbose)
    model = PoGeVon(**graph, d_in=1, d_hidden=hidden_size, d_ff=d_ff, ff_dropout=0.0, d_emb=d_emb).to(device)

    if verbose:
        print("\ntraining...")
    model = train(model, train_loader, valid_loader, device, epochs=epochs, lr=lr, patience=patience, verbose=verbose)
    torch.save(model.state_dict(), os.path.join(logdir, "pogevon_best.pt"))

    if verbose:
        print(f"\ntesting...\n\ttest_mae (scaled): {evaluate(model, test_loader, device):.4f}")
        print("\nreconstruct...")
    preds = reconstruct(model, imputegap_loader, scaler, device)
    imputed_matrix = utils_imp.reconstruction_window_based(preds=preds, nbr_timestamps=ts_m.shape[0], sliding_windows=stride,
                                                           verbose=verbose, deep_verbose=False)
    imputed_matrix = np.asarray(imputed_matrix)[:T]
    recov[m_mask] = imputed_matrix[m_mask]
    return recov