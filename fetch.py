"""Fetch only pinned JSON inputs. Never run code from the benchmark."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "26ec8ff5059dde62295ed876fbd28b036764493f"
BASE = f"https://raw.githubusercontent.com/morantejr/silentfail-bench/{REVISION}/silentfail_bench/data/"
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "inputs"


def prepare(offline=False):
    for name, digest in json.loads((ROOT / "inputs.json").read_text()).items():
        path = DATA / name
        if not path.exists() and not offline:
            print("Fetching", name, flush=True)
            with urlopen(BASE + name, timeout=90) as response:
                raw = response.read(48 * 1024**2)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch. Delete {path} to fetch it again.")


if __name__ == "__main__":
    prepare()
