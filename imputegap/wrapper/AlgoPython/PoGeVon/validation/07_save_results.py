"""
Saves the validation results in imputegap_assets/pogevon_validation (same structure as spin_validation):

    python 07_save_results.py checks      same_model/ and masking/                (runs 05 and 06)
    python 07_save_results.py training    same_training/ and reproduce_paper/     (needs the results of 02 and 04)
"""
import csv
import glob
import os
import re
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.abspath(os.path.join(HERE, "../../../../imputegap_assets/pogevon_validation"))
RESULTS = os.path.expanduser("~/pogevon-original/validation/results")
EXPORTED = os.path.expanduser("~/pogevon-original/validation/exported/air36.npz")
LOGS = os.path.expanduser("~/thesis/logs")
PAPER = {"mae": (19.494, 1.101), "mse": (1213.474, 125.529), "mre": (0.261, 0.015)}  # AQ36 in the paper
ORANGE, BLUE = "#d9622b", "#2a6fdb"


def save_text(lines, *path):
    with open(os.path.join(ASSETS, *path), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved ->", os.path.join(ASSETS, *path))


def save_plot(fig, *path):
    fig.savefig(os.path.join(ASSETS, *path), dpi=150)
    plt.close(fig)
    print("saved ->", os.path.join(ASSETS, *path))


# same_model
def same_model():
    r = runpy.run_path(os.path.join(HERE, "05_check_same_model.py"))
    a, b = r["a"], r["b"]
    shapes = [k for k in set(a) & set(b) if a[k].shape != b[k].shape]
    lines = [f"parameter names: authors {len(a)}, yours {len(b)}; only in authors: {sorted(set(a) - set(b))}; "
             f"only in yours: {sorted(set(b) - set(a))}; shape mismatches: {shapes}"]
    pairs = []
    for name in r["out_mine"]:
        x, y = r["out_original"][name], r["out_mine"][name]
        if name == "intermediate predictions":
            pairs += [(f"intermediate prediction {i + 1}", x[i], y[i]) for i in range(len(x))]
        else:
            pairs.append(("final x_hat" if name == "final imputation" else name, x, y))
    diffs = [float((x - y).abs().max()) for _, x, y in pairs]
    for i, (name, _, _) in enumerate(pairs):
        lines.append(f"  output {i} ({name}): max |diff| = {diffs[i]:.2e}")
    lines.append("RESULT: " + ("SAME model (identical outputs)" if max(diffs) < 1e-5 else "outputs DIFFER"))
    save_text(lines, "same_model", "output_diff.txt")


# masking
def gap_lengths(missing):
    lengths = []
    for col in np.asarray(missing, bool).T:
        padded = np.concatenate([[0], col.astype(int), [0]])
        lengths.extend(np.flatnonzero(np.diff(padded) == -1) - np.flatnonzero(np.diff(padded) == 1))
    return np.array(lengths) if lengths else np.array([0])


def masking():
    import torch
    r = runpy.run_path(os.path.join(HERE, "06_check_masking.py"))
    ok, mine, model, batch, known = r["ok"], r["mine"], r["model"], r["batch"], r["known"]
    result = lambda name: "PASS" if ok[name] else "CHECK"
    T, N = r["X"].shape
    lines = ["PoGeVon masking: ImputeGAP integration vs. original code", f"test matrix = {T} x {N}", ""]

    differences = int((r["authors_mask"] != r["train_mask"]).sum())
    lines += ["Test 1  training mask (observed AND NOT held-out)",
              f"        identical: {ok['1 training mask']}  ({r['train_mask'].sum()} usable values, {differences} differences)", ""]

    # whitening with several seeds
    seeds, never_unhides, fractions = [0, 1, 2, 3, 4], True, []
    for s in seeds:
        torch.manual_seed(s)
        r["original_training_step"](model, batch, mine.WHITEN_PROB)
        kept_authors = model.mask.bool()
        seen = []
        hook = model.register_forward_pre_hook(lambda m, args: seen.append(args[1].clone()))
        state = {k: v.clone() for k, v in model.state_dict().items()}
        torch.manual_seed(s)
        mine.train(model, [batch], [batch], torch.device("cpu"), epochs=1, lr=0.001, patience=1, verbose=False)
        hook.remove()
        model.load_state_dict(state)
        kept_mine = seen[0].bool()  # first call = the training step
        never_unhides &= not (kept_mine & ~known).any().item()
        fractions.append([(known & ~k).sum().item() / known.sum().item() for k in (kept_authors, kept_mine)])
    ok["2 whitening"] = bool(ok["2 whitening"] and never_unhides and np.allclose(fractions, 0.05, atol=0.01))
    lines += ["Test 2  whitening during training (whiten_prob = 0.05, same p for all samples)",
              f"        never un-hides missing values: {never_unhides}",
              f"        model input x identical to the original: {r['same_input']}"]
    lines += [f"        seed {s}: hidden fraction = original {f[0]:.3f}, ImputeGAP version {f[1]:.3f}"
              for s, f in zip(seeds, fractions)]

    full = r["get_dataloader"](r["X"], seq_len=r["WINDOW"], batch_size=32, verbose=False)[0]  # on complete data
    masks = {k: v for k, v in r["masks"].items() if k.startswith("paper")}
    masks["imputegap: PoGeVon internal hold-out (25 %)"] = full.dataset.eval_mask[..., 0].numpy().astype(bool)
    masks.update({f"ImputeGAP pattern: {p} ({r['RATE']:.0%})": m for p, m in r["patterns"].items()})
    lines += ["", f"Test 3  evaluation / missing-value masks on a {T} x {N} matrix",
              f"        {'mask':44s} {'rate':>6s} {'gaps':>5s} {'mean len':>9s} {'median':>7s} {'max':>5s} "
              f"{'series':>7s} {'co-missing':>11s}"]
    for name, m in masks.items():
        g = gap_lengths(m)
        lines.append(f"        {name:44s} {m.mean():6.1%} {(g > 0).sum():5d} {g.mean():9.1f} {np.median(g):7.1f} "
                     f"{g.max():5d} {m.any(axis=0).sum():7d} {(m.sum(axis=1) >= 2).mean():11.1%}")

    recov, incomp, observed = r["recov"], r["incomp"], r["observed"]
    missing = ~observed
    series, per_series = missing.any(axis=0).sum(), missing.sum(axis=0).max()
    lines += ["", "Test 4  recovPoGeVon() output",
              f"        observed values unchanged: {np.array_equal(recov[observed], incomp[observed])}; missing values "
              f"filled: {missing.sum()} -> {np.isnan(recov).sum()} left ({series} series out of {N} = {series / N:.0%} and "
              f"{per_series} out of {T} = {per_series / T:.0%} -> {missing.sum()} out of {T * N})", "",
              "Test 5  loss (same weights + same batch)",
              f"        original {r['loss_authors']:.6f}, ImputeGAP version {r['loss_mine']:.6f}; identical: {ok['4 loss']}", "",
              "Test 6  graph",
              f"        missing series have no edges: {r['no_edges']}", "",
              "Summary",
              f"        Test 1 training mask  : {result('1 training mask')}",
              f"        Test 2 whitening      : {result('2 whitening')}",
              f"        Test 4 final output   : {result('6 final output')}",
              f"        Test 5 loss           : {result('4 loss')}",
              f"        Test 6 graph          : {result('5 graph')}",
              "        Test 3 evaluation masks : documented"]
    save_text(lines, "masking", "masking_check.txt")

    fig, axes = plt.subplots(len(masks), 2, figsize=(14, 1.6 * len(masks)), gridspec_kw={"width_ratios": [4, 1]})
    for row, (name, m) in enumerate(masks.items()):
        axes[row, 0].imshow(m.T, aspect="auto", cmap="Greys", interpolation="nearest")
        axes[row, 0].set_title(name, fontsize=9, loc="left")
        axes[row, 0].set_yticks(range(N))
        axes[row, 0].set_ylabel("series", fontsize=8)
        axes[row, 1].hist(gap_lengths(m), bins=30, color="tab:blue")
        axes[row, 1].set_title("gap lengths", fontsize=8)
    axes[-1, 0].set_xlabel("time step")
    fig.suptitle("Missing-value masks: paper vs. PoGeVon in ImputeGAP (black = missing)", fontsize=11)
    fig.tight_layout()
    save_plot(fig, "masking", "masks.png")


# same_training and reproduce_paper
def read_scores(name):
    """last successful AQI-36 run of every seed: {seed: {mae, mse, mre}}"""
    path, scores = os.path.join(RESULTS, name), {}
    if os.path.exists(path):
        for row in csv.DictReader(open(path)):
            if row["dataset"] == "air36" and "FAILED" not in row.values():
                scores[int(row["seed"])] = {m: float(row[f"test_{m}"]) for m in PAPER}
    return dict(sorted(scores.items()))


def mean_std(scores, metric):
    values = [s[metric] for s in scores.values()]
    return np.mean(values), np.std(values, ddof=1) if len(values) > 1 else 0.0


def test_metrics(models):
    row = lambda *c: f"{c[0]:30s}{c[1]:19s}{c[2]:15s}{c[3]:17s}{c[4]}".rstrip()
    lines = ["AQI-36, test set, original units (µg/m³)", "", row("model", "seed", "test MAE", "test MSE", "test MRE")]
    for name, scores in models.items():
        for seed, s in scores.items():
            lines.append(row(name, str(seed), f"{s['mae']:.2f}", f"{s['mse']:.2f}", f"{s['mre']:.4f}"))
        (a, a_), (b, b_), (c, c_) = [mean_std(scores, m) for m in PAPER]
        lines.append(row(name, f"mean ± std (n={len(scores)})", f"{a:.2f} ± {a_:.2f}", f"{b:.2f} ± {b_:.2f}", f"{c:.4f} ± {c_:.4f}"))
    (a, a_), (b, b_), (c, c_) = PAPER.values()
    lines.append(row("paper (Wang et al. 2023)", "", f"{a:.2f} ± {a_:.2f}", f"{b:.2f} ± {b_:.2f}", f"{c:.3f} ± {c_:.3f}"))
    save_text(lines, "same_training", "test_metrics.txt")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    labels = {"mae": "test MAE (µg/m³)", "mse": "test MSE (µg/m³)²", "mre": "test MRE"}
    for ax, (metric, (paper, paper_std)) in zip(axes, PAPER.items()):
        ax.axhspan(paper - paper_std, paper + paper_std, color="#e0e0e0", zorder=0)
        ax.axhline(paper, color="#888888", ls="--", lw=1, zorder=1)
        ax.text(-0.55, paper + paper_std, f"paper {paper:.4g} ± {paper_std:.3g}", fontsize=8, color="#555555", va="bottom")
        for i, (scores, color) in enumerate(zip(models.values(), (ORANGE, BLUE))):
            mean, std = mean_std(scores, metric)
            ax.errorbar(i + 0.2, mean, yerr=std, fmt="o", ms=8, color=color, lw=2, capsize=5, zorder=3)
            ordered = sorted(scores.items(), key=lambda x: x[1][metric])
            for k, (seed, s) in enumerate(ordered):
                ax.plot(i - 0.15, s[metric], "o", ms=6, color=color, mec="white", zorder=4)
                left = k % 2 == 0  # alternate sides, so that close seeds stay readable
                ax.annotate(f"seed {seed}", (i - 0.15, s[metric]), xytext=(-6 if left else 6, 0), textcoords="offset points",
                            ha="right" if left else "left", va="center", fontsize=7, color="#666666")
        ax.set_xlim(-0.6, 1.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(models)
        ax.set_ylabel(labels[metric])
        ax.grid(axis="y", alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.02, "dots: single seeds   ·   marker with bar: mean ± std", ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_plot(fig, "same_training", "test_metrics.png")


def curve_original():
    """validation MAE per epoch, seed 1, from the progress bar of the original"""
    path, last = os.path.join(RESULTS, "original_air36_seed1.log"), {}
    if os.path.exists(path):
        text = open(path, errors="replace").read().replace("\r", "\n")
        for m in re.finditer(r"^Epoch (\d+): 100%\|.*?val_mae=([\d.e+-]+)", text, re.M):
            last[int(m.group(1)) + 1] = float(m.group(2))
    return list(last), list(last.values())


def curve_imputegap():
    """validation MAE per epoch, seed 1, from the newest finished Slurm log"""
    for path in sorted(glob.glob(os.path.join(LOGS, "pogevon_mine_*.out")), key=os.path.getmtime, reverse=True):
        text = open(path).read()
        if "dataset=air36 seed=1 " in text and "Test MAE" in text:
            std = float(np.load(EXPORTED)["std"])  # the log has scaled values -> back to µg/m³
            found = re.findall(r"epoch (\d+)/\d+\s+train_loss [\d.]+\s+val_mae ([\d.]+)", text)
            return [int(e) for e, _ in found], [float(v) * std for _, v in found]
    return [], []


def plot_curves(curves, *path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (epochs, values), label, color in curves:
        ax.plot(epochs, values, color=color, lw=1.3, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MAE")
    ax.grid(alpha=.3)
    if len(curves) > 1:
        ax.legend()
    fig.tight_layout()
    save_plot(fig, *path)


def training():
    original, imputegap = read_scores("original.csv"), read_scores("imputegap.csv")
    print(f"finished seeds: original {list(original)}, ImputeGAP version {list(imputegap)}")
    if original and imputegap:
        test_metrics({"original PoGeVon": original, "ImputeGAP version": imputegap})
    else:
        print("test_metrics: not saved, because one of the two versions has no finished run yet")

    a = (curve_original(), "original PoGeVon", ORANGE)
    b = (curve_imputegap(), "ImputeGAP version", BLUE)
    if original.get(1) and a[0][0]:
        plot_curves([a], "reproduce_paper", "val_mae_orig.png")
    if b[0][0]:
        plot_curves([b], "reproduce_paper", "val_mae_imputegap.png")
    if original.get(1) and a[0][0] and b[0][0]:
        plot_curves([a, b], "same_training", "val_mae_comparison.png")
    else:
        print("val_mae_comparison: not saved, because seed 1 is not finished in both versions yet")


if __name__ == "__main__":
    for folder in ("masking", "reproduce_paper", "same_model", "same_training"):
        os.makedirs(os.path.join(ASSETS, folder), exist_ok=True)
    step = sys.argv[1] if len(sys.argv) > 1 else "checks"
    if step == "checks":
        same_model()
        masking()
    else:
        training()
