"""Mirror all current final mmCIF coordinate files, excluding maps and attic revisions."""

import argparse
import json
import shutil
import subprocess
from datetime import UTC, datetime

from data.paths import data_root

SOURCE = "rsync://rsync.pdb-redo.eu/pdb-redo/"


def main() -> None:
    """Run a resumable rsync mirror and record whether it completed successfully."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--snapshot", required=True, help="Snapshot label, e.g. 2026-11-05")
    args = parser.parse_args()
    if not args.snapshot or any(c not in "0123456789-" for c in args.snapshot):
        parser.error("snapshot must use digits and hyphens")
    root = data_root(args.data_root)
    if not shutil.which("rsync"):
        parser.error("rsync is required")
    destination = root / "raw" / "pdb_redo" / f"snapshot-{args.snapshot}"
    destination.mkdir(parents=True, exist_ok=True)
    command = [
        "rsync",
        "-rt",
        "--partial",
        "--stats",
        "--timeout=120",
        "--contimeout=30",
        "--out-format=%n %l",
        "--exclude=attic/",
        "--include=*/",
        "--include=*_final.cif",
        "--include=LICENSE.txt",
        "--include=redo-version.txt",
        "--exclude=*",
        SOURCE,
        str(destination) + "/",
    ]
    record = {
        "source": SOURCE,
        "scope": "all current *_final.cif coordinate files; no attic or density maps",
        "started_at": datetime.now(UTC).isoformat(),
        "status": "running",
        "command": command,
        "note": "Live upstream; snapshot label is acquisition date, not an immutable release.",
    }
    status = destination / "acquisition.json"
    status.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Mirroring to {destination}; progress: {destination / 'download.log'}", flush=True)
    with (destination / "download.log").open("a", buffering=1) as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    record.update(exit_code=result.returncode, finished_at=datetime.now(UTC).isoformat())
    record["status"] = "complete" if result.returncode == 0 else "incomplete"
    status.write_text(json.dumps(record, indent=2) + "\n")
    if result.returncode:
        raise SystemExit(f"Mirror incomplete (rsync {result.returncode}); rerun to resume.")
    print("Coordinate mirror complete.", flush=True)


if __name__ == "__main__":
    main()
