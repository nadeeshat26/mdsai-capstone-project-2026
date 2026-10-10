"""Download and extract dataset archives with resume support and checksum logging."""

from __future__ import annotations

import hashlib
import tarfile
import time
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from ctfilter.utils.io import read_json, write_json
from ctfilter.utils.logging import get_logger

log = get_logger(__name__)

CHUNK = 1 << 20  # 1 MiB


def remote_size(url: str, timeout: float = 30) -> int | None:
    """Return the Content-Length of ``url`` via a HEAD request, or None if unknown."""
    r = requests.head(url, allow_redirects=True, timeout=timeout)
    r.raise_for_status()
    size = r.headers.get("Content-Length")
    return int(size) if size is not None else None


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, timeout: float = 60, max_retries: int = 5) -> Path:
    """Download ``url`` to ``dest``, resuming from a ``.part`` file if one exists.

    Uses HTTP Range requests. If the server ignores the Range header the download
    restarts from zero. Retries on connection errors with exponential back-off.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url)
    if dest.exists() and (total is None or dest.stat().st_size == total):
        log.info("Already downloaded: %s", dest)
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        done = part.stat().st_size if part.exists() else 0
        if total is not None and done >= total:
            break
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                if done and r.status_code != 206:
                    log.warning("Server ignored Range; restarting %s", dest.name)
                    done = 0
                mode = "ab" if done else "wb"
                with (
                    open(part, mode) as f,
                    tqdm(
                        total=total, initial=done, unit="B", unit_scale=True, desc=dest.name
                    ) as bar,
                ):
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        bar.update(len(chunk))
            break
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as e:
            wait = 2**attempt
            log.warning("Attempt %d/%d failed (%s); retrying in %ds", attempt, max_retries, e, wait)
            time.sleep(wait)
    else:
        raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")

    if total is not None and part.stat().st_size != total:
        raise RuntimeError(
            f"Size mismatch for {dest.name}: got {part.stat().st_size}, expected {total}"
        )
    part.rename(dest)
    return dest


def safe_extract(archive: Path, out_dir: Path) -> None:
    """Extract a tar archive, refusing members that escape ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            target = (root / m.name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe path in archive {archive.name}: {m.name}")
            if m.issym() or m.islnk():
                raise RuntimeError(f"Links not allowed in archive {archive.name}: {m.name}")
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(out_dir, members=tqdm(members, desc=f"extract {archive.name}"), **kwargs)


def download_all(cfg: dict[str, Any], names: list[str] | None = None) -> dict[str, Any]:
    """Download and extract every entry in ``cfg['downloads']`` (or only ``names``).

    Writes a manifest (url, bytes, sha256, timestamps) to ``<downloads_dir>/manifest.json``.
    """
    dl_dir = Path(cfg["paths"]["downloads_dir"])
    manifest_path = dl_dir / "manifest.json"
    manifest: dict[str, Any] = read_json(manifest_path) if manifest_path.exists() else {}

    for item in cfg["downloads"]:
        if names and item["name"] not in names:
            continue
        url = item["url"]
        archive = dl_dir / url.rsplit("/", 1)[-1]
        download(url, archive)
        entry = manifest.get(item["name"], {})
        size = archive.stat().st_size
        if entry.get("bytes") != size or "sha256" not in entry:
            log.info("Computing SHA-256 of %s", archive.name)
            entry = {
                "url": url,
                "file": str(archive),
                "bytes": size,
                "sha256": sha256_file(archive),
                "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        log.info("%s: %.1f MB sha256=%s", item["name"], size / 1e6, entry["sha256"][:16])

        out_dir = Path(item["extract_to"])
        marker = out_dir / ".extracted"
        if not marker.exists():
            safe_extract(archive, out_dir)
            marker.write_text(entry["sha256"])
            entry["extracted_to"] = str(out_dir)
        manifest[item["name"]] = entry
        write_json(manifest, manifest_path)
    return manifest
