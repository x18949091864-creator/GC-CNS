"""Build checksummed graph shards from the exact archive and frozen row identities."""
from collections import OrderedDict
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from .datasets import MANIFESTS, digest, read_split


def records(stream, chunk=1 << 20):
    """Decode a top-level JSON array incrementally, retaining one object at a time."""
    decoder = json.JSONDecoder()
    buf = stream.read(chunk).lstrip()
    if not buf.startswith("["):
        raise ValueError("Raw member must be a JSON array")
    buf = buf[1:]
    first = True
    while True:
        if len(buf) < chunk // 4:
            buf += stream.read(chunk)
        buf = buf.lstrip()
        if buf.startswith("]"):
            if buf[1:].strip() or stream.read().strip():
                raise ValueError("Unexpected trailing JSON data")
            return
        if not first:
            if not buf.startswith(","):
                raise ValueError("Invalid JSON record boundary")
            buf = buf[1:].lstrip()
        first = False
        while True:
            try:
                obj, end = decoder.raw_decode(buf)
                break
            except json.JSONDecodeError:
                data = stream.read(chunk)
                if not data:
                    raise
                buf += data
        yield obj
        buf = buf[end:]


def archive_rows(archive, rows, dataset, field):
    if not rows:
        raise ValueError("No frozen identities selected")
    sha, member, key, units = MANIFESTS[dataset]
    if field not in units or digest(archive) != sha:
        raise ValueError("Dataset field or archive identity mismatch")
    pending = {int(row["raw_index"]): row for row in rows}
    with ZipFile(archive) as zf:
        if zf.namelist() != [member]:
            raise ValueError("Unexpected dataset ZIP members")
        with zf.open(member) as source:
            stream = io.TextIOWrapper(source, encoding="utf-8")
            for index, obj in enumerate(records(stream)):
                row = pending.pop(index, None)
                if row is None:
                    continue
                y = obj[field]
                if (str(obj[key]) != row["sample_id"] or isinstance(y, bool)
                        or not isinstance(y, (int, float)) or not math.isfinite(y)
                        or (units[field] == "eV" and y < 0)):
                    raise ValueError(f"Bad identity or target at archive row {index}")
                yield row, obj["atoms"], y
                if not pending:
                    return
    raise ValueError(f"{len(pending)} frozen rows are missing")


def build(backbone, split_file, archive, field, output, splits, shard_size=128, limit=None):
    all_rows = read_split(split_file)
    if shard_size < 1 or not splits or set(splits) - {"train", "validation", "test"}:
        raise ValueError("Invalid shard size or split")
    selected = [r for split in splits for r in all_rows if r["split"] == split]
    if not selected:
        raise ValueError("The manifest did not supply the requested splits")
    if limit is not None:
        if "test" in splits or limit < 1:
            raise ValueError("Use a positive subset limit on train/validation only")
        selected = [r for s in splits for r in [r for r in selected if r["split"] == s][:limit]]
    data = archive_rows(archive, selected, backbone.dataset, field)
    return write_cache(backbone, data, selected, output, shard_size, source={
        "archive_sha256": MANIFESTS[backbone.dataset][0], "split_sha256": digest(split_file),
        "field": field, "unit": MANIFESTS[backbone.dataset][3][field],
        "subset": limit is not None})


def write_cache(backbone, records, rows, output, shard_size, source):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / "cache"
        staged.mkdir()
        shards, locations, buffer = [], {}, []

        def flush():
            if not buffer:
                return
            name = f"shard_{len(shards):06d}.pt"
            torch.save(buffer, staged / name)
            shards.append({"name": name, "sha256": digest(staged / name), "size": len(buffer)})
            buffer.clear()

        for row, atoms, target in records:
            raw = int(row["raw_index"])
            if raw in locations:
                raise ValueError("Repeated graph ID")
            graph, c = backbone.graph(atoms, target)
            locations[raw] = [len(shards), len(buffer)]
            buffer.append((graph, c, (str(row["sample_id"]), raw, float(target))))
            if len(buffer) == shard_size:
                flush()
        flush()
        ordered = {}
        for row in rows:
            raw = int(row["raw_index"])
            ordered.setdefault(row["split"], []).append({**row, "location": locations[raw]})
        meta = {"format": 1, "backbone": backbone.name, "dataset": backbone.dataset,
                "task": backbone.task, "source": source, "shards": shards, "splits": ordered}
        (staged / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return meta


class GraphCache:
    """Only open verified graph shards from a trusted local generator.

    Native DGL/PyG objects require unrestricted PyTorch deserialization.
    """
    def __init__(self, root, split, keep=4):
        self.root = Path(root).resolve()
        self.meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.rows = self.meta["splits"][split]
        self.keep = keep
        self.memory = OrderedDict()
        if not self.rows or keep < 1:
            raise ValueError("Empty split or cache size")
        if len({int(r["raw_index"]) for r in self.rows}) != len(self.rows):
            raise ValueError("Repeated raw identity in graph manifest")
        for i, item in enumerate(self.meta["shards"]):
            path = self.root / item["name"]
            if item["name"] != f"shard_{i:06d}.pt" or digest(path) != item["sha256"]:
                raise ValueError(f"Graph shard SHA256 mismatch: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        row = self.rows[key]
        shard, offset = row["location"]
        if shard not in self.memory:
            item = self.meta["shards"][shard]
            values = torch.load(self.root / item["name"], map_location="cpu", weights_only=False)
            if len(values) != item["size"]:
                raise ValueError("Graph shard row count mismatch")
            self.memory[shard] = values
            if len(self.memory) > self.keep:
                self.memory.popitem(last=False)
        self.memory.move_to_end(shard)
        graph, comp, identity = self.memory[shard][offset]
        if identity[:2] != (row["sample_id"], int(row["raw_index"])):
            raise ValueError(f"Graph identity mismatch at {row}")
        return graph, comp, identity
