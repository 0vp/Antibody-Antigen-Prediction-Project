"""Isolated Python3.10 official torch-cluster CPU neighbor backend.

Only simple tensor dictionaries cross the process boundary. This script never
loads a model, labels or an application dataset, and installs no packages.
"""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tmp/gearnet-py310-deps"))

import torch
import torch_cluster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace native neighbor results")
    torch.set_num_threads(1)
    samples = torch.load(args.input, weights_only=True, map_location="cpu")
    result = {}
    for identifier, coordinates in samples.items():
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not torch.isfinite(coordinates).all():
            raise ValueError("Finite compact CA coordinates required")
        result[identifier] = dict(radius=torch_cluster.radius_graph(coordinates, r=10., loop=False,
            max_num_neighbors=32, num_workers=1), knn=torch_cluster.knn_graph(coordinates, k=10,
            loop=False, num_workers=1))
    torch.save(dict(samples=result, runtime=dict(torch=str(torch.__version__), torch_cluster=str(torch_cluster.__version__),
        threads=1, device="cpu", radius=10., cap=32, k=10)), args.output)


if __name__ == "__main__":
    main()
