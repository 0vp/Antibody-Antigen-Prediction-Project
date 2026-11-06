"""Pinned, resumable release download with checksum verification before extraction."""

import hashlib
import json
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://zenodo.org/api/records/22019991/files/splits.tar.gz/content"
SIZE = 889347536
MD5 = "ada2fdd573418877d7eaa87afe92044e"
VERSION = "0.2.0"


def verify(path: Path) -> None:
    """Check against the publisher's release size and digest."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if path.stat().st_size != SIZE or digest != MD5:
        raise ValueError(f"Release checksum/size mismatch: {path}")


def download(root: Path, workers: int = 4) -> Path:
    """Download fixed byte ranges with curl; retain chunks for retry after interruption."""
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    directory = root / "raw" / "sabdab2" / VERSION
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "splits.tar.gz"
    if archive.exists():
        verify(archive)
        return archive
    # Fixed boundaries allow changing worker count without invalidating saved chunks.
    chunk_size = 32 * 1024 * 1024
    ranges = [(i, min(i + chunk_size, SIZE) - 1) for i in range(0, SIZE, chunk_size)]

    def fetch(bounds: tuple[int, int]) -> Path:
        start, end = bounds
        chunk = directory / f"chunk-{start:010d}.part"
        expected = end - start + 1
        if chunk.exists() and chunk.stat().st_size == expected:
            return chunk
        temporary = chunk.with_suffix(".tmp")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "4",
                "--range",
                f"{start}-{end}",
                URL,
                "--output",
                str(temporary),
            ],
            check=True,
        )
        if temporary.stat().st_size != expected:
            raise ValueError(f"Server returned an unexpected range size: {temporary}")
        temporary.replace(chunk)
        print(f"Downloaded bytes {start}-{end}", flush=True)
        return chunk

    with ThreadPoolExecutor(max_workers=workers) as executor:
        chunks = list(executor.map(fetch, ranges))
    temporary_archive = directory / "splits.tar.gz.assembling"
    with temporary_archive.open("wb") as output:
        for chunk in chunks:
            with chunk.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    output.write(block)
    verify(temporary_archive)
    temporary_archive.replace(archive)
    for chunk in chunks:
        chunk.unlink()
    (directory / "provenance.json").write_text(
        json.dumps(
            {
                "version": VERSION,
                "url": URL,
                "md5": MD5,
                "size_bytes": SIZE,
                "doi": "10.5281/zenodo.22019991",
            },
            indent=2,
        )
        + "\n"
    )
    return archive


def extract(archive: Path) -> Path:
    """Extract a verified archive into a staging directory, then publish atomically."""
    verify(archive)
    target = archive.parent / "extracted"
    marker = target / ".complete"
    if marker.exists():
        # Native filenames can collide on ExFAT/default macOS filesystems.
        from data.preprocessing.sabdab2.sources import ensure_case_safe_sources

        ensure_case_safe_sources(archive.parents[3])
        return target
    staging = archive.parent / "extracted.partial"
    staging.mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as stream:
        # A structure release should contain only regular files and directories.
        for member in stream:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported archive member: {member.name}")
            stream.extract(member, staging, filter="data")
    (staging / ".complete").write_text(MD5 + "\n")
    staging.rename(target)
    from data.preprocessing.sabdab2.sources import ensure_case_safe_sources

    ensure_case_safe_sources(archive.parents[3])
    return target
