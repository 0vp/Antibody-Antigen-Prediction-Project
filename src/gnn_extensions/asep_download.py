"""Resumable download of the pinned official AsEP 1.2.0 release.

Downloads independent 32 MiB HTTP ranges into a persistent chunk cache. Every
response must match its requested Content-Range; completed chunks have local
SHA256 sidecars. The assembled archive is published only after checking the
known release size and full SHA256. Extraction is a separate ``asep_data`` step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

URL = "https://zenodo.org/api/records/11495514/files/asep-dataset.zip/content"
EXPECTED_BYTES = 2_638_740_834
EXPECTED_SHA256 = "07889a0eab3dd5efbdf4ad141497d2287cbd9350bd95212fc9bb0a2028c41cff"
CHUNK_BYTES = 32 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: Path) -> None:
    if not path.is_file() or path.stat().st_size != EXPECTED_BYTES:
        raise ValueError(f"Existing archive has the wrong size; leaving it intact: {path}")
    if sha256(path) != EXPECTED_SHA256:
        raise ValueError(f"Archive SHA256 differs from the pinned release; leaving it intact: {path}")


def _download_chunk(directory: Path, start: int, end: int) -> Path:
    name = f"{start:010d}-{end:010d}"
    target, partial = directory / f"{name}.bin", directory / f"{name}.part"
    sidecar = directory / f"{name}.json"
    size = end - start + 1
    identity = {"url": URL, "start": start, "end": end, "total": EXPECTED_BYTES}
    if target.exists():
        if target.stat().st_size != size:
            raise ValueError(f"Chunk cache has the wrong size; leaving it intact: {target}")
        # Recover interruption between publishing the chunk and its sidecar.
        if not sidecar.exists():
            with sidecar.open("x", encoding="utf8") as stream:
                json.dump({**identity, "sha256": sha256(target)}, stream, indent=2)
        saved = json.loads(sidecar.read_text())
        if any(saved.get(key) != value for key, value in identity.items()) or saved.get("sha256") != sha256(target):
            raise ValueError(f"Chunk cache verification failed; leaving it intact: {target}")
        return target
    for attempt in range(3):
        try:
            done = partial.stat().st_size if partial.exists() else 0
            if done > size:
                raise ValueError(f"Partial chunk exceeds expected range: {partial}")
            if done < size:
                current = start + done
                headers = {"Range": f"bytes={current}-{end}", "Accept-Encoding": "identity"}
                with requests.get(URL, headers=headers, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    expected_range = f"bytes {current}-{end}/{EXPECTED_BYTES}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError(f"Server did not honor exact requested range {expected_range}")
                    if "Content-Length" in response.headers and int(response.headers["Content-Length"]) != end - current + 1:
                        raise ValueError("Range response Content-Length is inconsistent")
                    with partial.open("ab" if partial.exists() else "xb") as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            output.write(chunk)
            if partial.stat().st_size != size:
                raise OSError(f"Incomplete range download: {partial}")
            metadata = {**identity, "sha256": sha256(partial)}
            # Hard links provide atomic publication without replacing a file.
            os.link(partial, target)
            with sidecar.open("x", encoding="utf8") as stream:
                json.dump(metadata, stream, indent=2)
            partial.unlink()
            return target
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable download state")


def download(root: Path, threads: int = 4) -> Path:
    if not 1 <= threads <= 8:
        raise ValueError("Use between one and eight download threads")
    root = root.resolve()
    destination = root / "data/raw/asep-dataset.zip"
    if destination.exists():
        verify_archive(destination)
        print("verified existing archive", destination, flush=True)
        return destination
    chunks = root / "data/raw/asep_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(start + CHUNK_BYTES, EXPECTED_BYTES) - 1)
              for start in range(0, EXPECTED_BYTES, CHUNK_BYTES)]
    completed = {}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(_download_chunk, chunks, start, end): (start, end)
                   for start, end in ranges}
        for future in as_completed(futures):
            start, end = futures[future]
            completed[start] = future.result()
            print(f"verified chunks {len(completed)}/{len(ranges)}", flush=True)
    temporary = destination.with_name(f"{destination.name}.assembling-{os.getpid()}.part")
    with temporary.open("xb") as output:
        for start, _ in ranges:
            with completed[start].open("rb") as stream:
                shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)
    verify_archive(temporary)
    try:
        os.link(temporary, destination)
    except FileExistsError:
        # Another downloader may have finished first; never replace its file.
        verify_archive(destination)
    temporary.unlink()
    print("verified downloaded archive", destination, flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    download(Path(__file__).resolve().parents[2], threads=args.threads)
