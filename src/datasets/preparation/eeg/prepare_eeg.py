import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat


ROOT = Path(__file__).resolve().parents[4]  
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "imputegap" / "datasets"
SFREQ, DURATION = 128, 40  


STANDARD = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]

BIPOLAR = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4",
           "P4-O2", "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2", "FZ-CZ", "CZ-PZ", "T7-FT9", "FT9-FT10", "FT10-T8"]


DATASETS = {
    "ds004504_sub-001": ("ds004504/derivatives/sub-001/eeg/sub-001_task-eyesclosed_eeg.set", 0, None),
    "chbmit_chb01": ("chbmit/chb01_03.edf", 300, BIPOLAR),
    "siena_PN00": ("siena/PN00-1.edf", 434, STANDARD),
    "helsinki_eeg1": ("helsinki/eeg1.edf", 470, [c for c in STANDARD if c != "Cz"]),
    "hdeeg_S055": ("hdeeg/S055 20140228 0922.fil.seg..mat", 20, None),
}


def load_set(path):
    return mne.io.read_raw_eeglab(path, verbose="error").pick("eeg")


def load_edf(path, channels):
    raw = mne.io.read_raw_edf(path, verbose="error")
    # "EEG Fp1-REF" -> "fp1"
    names = {ch.replace("EEG ", "").replace("-REF", "").strip().lower(): ch for ch in raw.ch_names}
    return raw.pick([names[c.lower()] for c in channels])


def load_mat(path):
    print("variables in the file:", whosmat(path))
    segments = [v for v in whosmat(path) if len(v[1]) == 2 and min(v[1]) > 100]  
    name = max(segments, key=lambda v: v[1][1])[0]  
    x = loadmat(path, variable_names=[name])[name][:256] * 1e-6  
    return mne.io.RawArray(x, mne.create_info(len(x), 250, "eeg"), verbose="error")


for codename in sys.argv[1:] or DATASETS:  
    if (OUT / f"{codename}.txt").exists():
        print(f"{codename}: already in ImputeGAP, skipped")
        continue

    file, start, channels = DATASETS[codename]
    dataset, subject = codename.split("_")
    if file.endswith(".set"):
        raw = load_set(RAW / file)
    elif file.endswith(".edf"):
        raw = load_edf(RAW / file, channels)
    else:
        raw = load_mat(RAW / file)
    orig_sfreq = raw.info["sfreq"]


    margin = 0 if dataset == "ds004504" else 10  
    raw.crop(start - margin, start + DURATION + margin).load_data(verbose="error")
    if margin > 0:
        raw.filter(0.5, 45, picks="all", verbose="error")
    raw.resample(SFREQ, verbose="error")
    X = raw.get_data().T[margin * SFREQ:(margin + DURATION) * SFREQ]

    std = X.std(axis=0)
    print(f"{codename}: {X.shape}, NaN: {np.isnan(X).sum()}, std per channel: {std.min():.1e} to {std.max():.1e} V, "
          f"flat channels: {(std < 1e-8).sum()}")
    np.savetxt(OUT / f"{codename}.txt", X, delimiter=" ", fmt="%.9e")

    
    montage = raw.get_montage()
    positions = montage.get_positions()["ch_pos"] if montage is not None else {}
    meta = {"dataset": dataset, "subject": subject, "source_file": file, "start_s": start, "ch_names": raw.ch_names,
            "ch_pos": {ch: list(map(float, p)) for ch, p in positions.items()}, "orig_sfreq": orig_sfreq,
            "sfreq": SFREQ, "n_times": X.shape[0], "n_channels": X.shape[1], "duration_s": DURATION, "unit": "V"}
    if dataset == "ds004504":
        patients = pd.read_csv(RAW / "ds004504" / "participants.tsv", sep="\t", index_col="participant_id")
        meta.update(patients.loc[subject].to_dict())  
    (PROCESSED / dataset).mkdir(parents=True, exist_ok=True)
    with open(PROCESSED / dataset / f"{subject}.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)