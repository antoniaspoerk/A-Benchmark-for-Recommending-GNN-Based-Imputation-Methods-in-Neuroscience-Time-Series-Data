import os
import subprocess
import sys

REPO_URL = "https://github.com/Derek-Wds/PoGeVon.git"
COMMIT = "2db507df670c13ab727fde796cf26e0f83e835b5"
REPO = os.path.expanduser("~/pogevon-original/PoGeVon")
DATA_URL = "https://drive.google.com/file/d/1kmY2MMlga1ryasGsAHXslKNI3F2l19IT/view"
FILES = ["air_quality/small36.h5", "air_quality/adjacency.npy", "air_quality/position.npy", "air_quality/adjacency_label.npy"]
for name in ["PEMS04", "PEMS07", "PEMS11"]:
    FILES += [f"pems/{name}/{f}" for f in ["data.npy", "station.csv", "adjacency_point.npy", "position_point.npy",
                                           "adjacency_point_label.npy"]]


def clone_repository():
    if not os.path.isdir(REPO):
        os.makedirs(os.path.dirname(REPO), exist_ok=True)
        subprocess.run(["git", "clone", REPO_URL, REPO], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "--quiet", COMMIT], check=True)
    print(f"Repository: {REPO} at commit {COMMIT[:7]}")


def print_versions():
    import pytorch_lightning
    import torch
    import torchmetrics
    print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
          f"pytorch-lightning {pytorch_lightning.__version__} | torchmetrics {torchmetrics.__version__}")


def check_datasets():
    folder = os.path.join(REPO, "datasets")
    missing = [f for f in FILES if not os.path.exists(os.path.join(folder, f))]
    for f in missing:
        print("MISSING:", f)
    if missing:
        print(f"Download the datasets from {DATA_URL}\nand unzip them into {folder}")
    else:
        print("All dataset files found.")


if __name__ == "__main__":
    clone_repository()
    print_versions()
    check_datasets()
