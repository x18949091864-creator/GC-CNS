"""Archive and ordered split input checks. Model graph building stays backbone-specific."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

MANIFESTS = {
    "jarvis": ("03e5af365067117d97c73b83fc74b86f79cdba4cc592b346f5aa2209a24c3925",
               "jdft_3d-8-18-2021.json", "jid",
               {"formation_energy_peratom":"eV/atom","optb88vdw_total_energy":"eV/atom","optb88vdw_bandgap":"eV"}),
    "mp2018": ("0f5deb0beebd22131b98ab2be551b12edfed9838841e627210f564c4e83f425f",
               "megnet.json", "id", {"e_form":"eV/atom","gap pbe":"eV"}),
}


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def read_split(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [int(r["raw_index"]) for r in rows]
    if len(keys) != len(set(keys)) or any(x < 0 for x in keys):
        raise ValueError("Nonunique or invalid archive indices")
    return rows


def extract_targets(archive, member, id_field, label, split, expected_sha):
    """Bind scalar archive values to the frozen raw indices and sample IDs."""
    import math
    if digest(archive) != expected_sha:
        raise ValueError("Archive SHA256 mismatch")
    selected = {int(r["raw_index"]):r for r in split}
    values = {}
    with ZipFile(archive) as zf:
        if zf.namelist() != [member]:
            raise ValueError("Unexpected members in the frozen archive")
        with zf.open(member) as source:
            stream = io.TextIOWrapper(source,encoding="utf-8")
            # The fallback parser handles a top-level JSON array incrementally.
            decoder = json.JSONDecoder()
            buffer = stream.read(1 << 19).lstrip()
            if not buffer.startswith("["):
                raise ValueError("Expected an archive JSON array")
            buffer = buffer[1:]
            raw_index = 0
            while True:
                buffer = buffer.lstrip()
                if len(buffer) < 1 << 17:
                    buffer += stream.read(1 << 19)
                    buffer = buffer.lstrip()
                if buffer.startswith("]"):
                    if len(values) != len(selected):
                        raise ValueError("Some frozen identities were absent from the archive")
                    break
                if raw_index:
                    if not buffer.startswith(","):
                        raise ValueError("Unexpected record boundary")
                    buffer = buffer[1:].lstrip()
                while True:
                    try:
                        val,end = decoder.raw_decode(buffer)
                        break
                    except json.JSONDecodeError:
                        more = stream.read(1 << 19)
                        if not more:
                            raise
                        buffer += more
                if raw_index in selected:
                    row = selected[raw_index]
                    if str(val[id_field]) != row["sample_id"]:
                        raise ValueError(f'Mismatched stable ID at archive row {raw_index}')
                    scalar = val[label]
                    if isinstance(scalar, bool) or not isinstance(scalar,(int,float)) or not math.isfinite(scalar):
                        raise ValueError(f"Invalid frozen target at archive row {raw_index}")
                    if label in {"optb88vdw_bandgap","gap pbe"} and scalar < 0:
                        raise ValueError(f"Negative raw bandgap at archive row {raw_index}")
                    values[raw_index] = scalar
                raw_index += 1
                buffer = buffer[end:]
    return [{**r, "target":values[int(r["raw_index"])]} for r in split]
