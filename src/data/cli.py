"""Command-line entry points for reproducible dataset acquisition."""

import argparse
import json

from data.download import download, extract
from data.inventory import inspect_release
from data.paths import data_root


def main() -> None:
    """Fetch and optionally extract the pinned release onto configured storage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "prepare", "inspect"])
    parser.add_argument("--data-root", help="Existing external data directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = data_root(args.data_root)
    if args.command == "inspect":
        print(json.dumps(inspect_release(root), indent=2))
        return
    archive = download(root, args.workers)
    print(archive if args.command == "download" else extract(archive), flush=True)


if __name__ == "__main__":
    main()
