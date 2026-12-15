"""Acquire only the whitelisted files from a pinned official backbone archive."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

from .datasets import digest


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def read_lock(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify(root, pin):
    root = Path(root).resolve()
    for name, want in pin["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or _hash(path.read_bytes()) != want:
            raise ValueError(f"Upstream SHA256 mismatch: {name}")
    return root


def acquire(pin, destination, archive=None):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        zip_path = Path(scratch) / "source.zip"
        if archive is None:
            url = f"https://codeload.github.com/{pin['repository']}/zip/{pin['commit']}"
            urlretrieve(url, zip_path)
        else:
            zip_path = Path(archive)
        staged = Path(scratch) / "source"
        with ZipFile(zip_path) as zf:
            # GitHub archive packaging can change. Require its embedded commit and all
            # pinned file bytes when the complete archive hash is not the frozen hash.
            if digest(zip_path) != pin["archive_sha256"] and zf.comment.decode("ascii") != pin["commit"]:
                raise ValueError("Upstream archive has neither the frozen SHA256 nor the pinned commit")
            prefix = next(iter(zf.namelist())).split("/")[0]
            for name, want in pin["files"].items():
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Invalid upstream file path")
                data = zf.read(f"{prefix}/{name}")
                if _hash(data) != want:
                    raise ValueError(f"Upstream SHA256 mismatch: {name}")
                output = staged / name
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(data)
        verify(staged, pin).rename(destination)
    return verify(destination, pin)
