"""Download + integrity-check + extract the NASA PCoE battery archive.

* Streams the outer zip with resume-safe temp file and verifies exact byte size + SHA-256.
* Extracts the six inner archives and SKIPS the 25-28 "P1" archive, which is a byte-identical
  duplicate of cells 25-28 inside the 25-44 archive (verified, not assumed: if a .mat file shows
  up twice we compare hashes and fail loudly on a content conflict).

Usage:  python -m src.data.download_data [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import tempfile
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from src.common import INTERIM_DIR, RAW_DIR, load_config

log = logging.getLogger(__name__)
CHUNK = 1 << 20
MAT_RE = re.compile(r"(B\d{4})\.mat$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify_archive(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    size = path.stat().st_size
    if size != expected_bytes:
        raise ValueError(f"{path.name}: size {size} != expected {expected_bytes}")
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(f"{path.name}: sha256 {digest} != expected {expected_sha256}")


class DatasetUnavailableError(RuntimeError):
    def __init__(self, url: str, dest: Path, cause: Exception):
        super().__init__(
            f"Could not download {url} ({cause}).\n"
            "The public mirror may have moved. Options:\n"
            f"  1. Place the original archive in {dest.parent}/ (any name matching "
            "'*Battery*Data*Set*.zip'); it will be SHA-256 verified.\n"
            "  2. Set NASA_PCOE_URL to a new mirror of the same archive.\n"
            "  3. Point the pipeline at already-extracted B00xx.mat files:\n"
            "       python -m src.data.build --mat-dir path/to/mat_files"
        )


def download(url: str, dest: Path, expected_bytes: int, expected_sha256: str,
             force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        try:
            verify_archive(dest, expected_bytes, expected_sha256)
            log.info("Archive already present and verified: %s", dest)
            return dest
        except ValueError as exc:
            log.warning("Existing archive failed verification (%s); re-downloading", exc)

    # Manually downloaded copies often keep the human-readable name ("5. Battery Data Set.zip").
    for alt in sorted(dest.parent.glob("*Battery*Data*Set*.zip")):
        if alt != dest and alt.stat().st_size == expected_bytes:
            verify_archive(alt, expected_bytes, expected_sha256)
            log.info("Using manually placed archive %s (verified)", alt)
            return alt

    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("Downloading %s", url)
    try:
        resp = urllib.request.urlopen(url, timeout=60)
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        raise DatasetUnavailableError(url, dest, exc) from exc
    with resp, open(tmp, "wb") as out:
        done = 0
        next_report = 0
        while chunk := resp.read(CHUNK):
            out.write(chunk)
            done += len(chunk)
            if done >= next_report:
                log.info("  %.1f / %.1f MB", done / 1e6, expected_bytes / 1e6)
                next_report += 25 * CHUNK
    verify_archive(tmp, expected_bytes, expected_sha256)
    tmp.replace(dest)
    log.info("Verified sha256=%s", expected_sha256)
    return dest


def extract(archive: Path, out_dir: Path, duplicate_pattern: str) -> dict:
    """Extract every B00xx.mat from nested zips into out_dir (flat). Returns a manifest."""
    dup_re = re.compile(duplicate_pattern)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"skipped_inner_archives": [], "cells": {}, "duplicates_verified": []}

    def handle_mat(name: str, payload: bytes, source: str) -> None:
        m = MAT_RE.search(name)
        if not m:
            return
        cell_id = m.group(1).upper()
        digest = hashlib.sha256(payload).hexdigest()
        if cell_id in manifest["cells"]:
            if manifest["cells"][cell_id]["sha256"] != digest:
                raise ValueError(f"Conflicting content for {cell_id} in {source}")
            manifest["duplicates_verified"].append({"cell_id": cell_id, "source": source})
            return
        (out_dir / f"{cell_id}.mat").write_bytes(payload)
        manifest["cells"][cell_id] = {"sha256": digest, "source": source, "bytes": len(payload)}

    def walk(zf: zipfile.ZipFile, source: str) -> None:
        # Process canonical archives before the known duplicate so the duplicate is the one
        # that gets compared-and-dropped.
        names = sorted(zf.namelist(), key=lambda n: bool(dup_re.search(n)))
        for name in names:
            if name.endswith("/"):
                continue
            if name.lower().endswith(".zip"):
                if dup_re.search(name):
                    manifest["skipped_inner_archives"].append(name)
                    # Still open it to PROVE it is a duplicate rather than silently trusting it.
                with zf.open(name) as inner_fh, zipfile.ZipFile(_spool(inner_fh)) as inner:
                    walk(inner, f"{source}/{name}")
            elif name.lower().endswith(".mat"):
                handle_mat(name, zf.read(name), f"{source}/{name}")

    with zipfile.ZipFile(archive) as zf:
        walk(zf, archive.name)
    manifest["n_cells"] = len(manifest["cells"])
    return manifest


def _spool(fh) -> tempfile.SpooledTemporaryFile:
    spooled = tempfile.SpooledTemporaryFile(max_size=64 * CHUNK)
    shutil.copyfileobj(fh, spooled)
    spooled.seek(0)
    return spooled


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download and re-extract")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ds = load_config()["dataset"]
    url = os.getenv("NASA_PCOE_URL", ds["url"])
    archive = download(url, RAW_DIR / ds["archive_name"], ds["expected_bytes"],
                       ds["expected_sha256"], force=args.force)
    mat_dir = INTERIM_DIR / "nasa_pcoe_mat"
    manifest_path = mat_dir / "manifest.json"
    if manifest_path.exists() and not args.force:
        log.info("Already extracted: %s", mat_dir)
        return mat_dir
    manifest = extract(archive, mat_dir, ds["duplicate_inner_archive_pattern"])
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Extracted %d cells; skipped %s; verified %d duplicate .mat files",
             manifest["n_cells"], manifest["skipped_inner_archives"],
             len(manifest["duplicates_verified"]))
    return mat_dir


if __name__ == "__main__":
    main()
