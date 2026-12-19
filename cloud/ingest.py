"""Stream the original Azure trace without extracting function-level files."""

import csv
import hashlib
import json
import re
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

SHA = "aff8b3ca7240a41a109e4ee598e0a96e45fcb92e7b8395ac19cb3748cd260d89"
URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build():
    p = Path("work/azure.tar.xz")
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        if digest(tmp) != SHA:
            raise ValueError("Source changed")
        tmp.replace(p)
    if digest(p) != SHA:
        raise ValueError("Invalid Azure archive")
    sums = defaultdict(lambda: np.zeros(20160, dtype="int64"))
    counts = {}
    with tarfile.open(p, "r|xz", bufsize=1024 * 1024) as tar:
        for member in tar:
            m = re.fullmatch(
                r"invocations_per_function_md\.anon\.d(\d\d)\.csv", member.name
            )
            if not m:
                continue
            d = int(m[1])
            assert 1 <= d <= 14 and d not in counts
            f = tar.extractfile(member)
            head = f.readline().strip().decode().split(",")
            assert head == ["HashOwner", "HashApp", "HashFunction", "Trigger"] + list(
                map(str, range(1, 1441))
            )
            n = 0
            for row in f:
                if not row.strip():
                    continue
                *_, trigger, raw = row.split(b",", 4)
                k = trigger.decode().strip().lower() or "other"
                if not re.fullmatch(r"[a-z_]+", k):
                    raise ValueError(k)
                x = np.fromstring(raw.strip(), dtype=np.int64, sep=",")
                if x.size != 1440 or x.min() < 0:
                    raise ValueError((d, n))
                sums[k][(d - 1) * 1440 : d * 1440] += x
                n += 1
            counts[d] = n
            print(d, n, list(sums), flush=True)
    if len(counts) != 14 or min(counts.values()) < 1:
        raise ValueError(counts)
    dst = Path("data/minutes.csv")
    ks = sorted(sums)
    with dst.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["minute", *ks])
        w.writerows(zip(range(20160), *(sums[k] for k in ks)))
    Path("data/manifest.json").write_text(
        json.dumps(
            {
                "source": URL,
                "sha256": SHA,
                "aggregate": digest(dst),
                "function_days": counts,
                "totals": {k: int(sums[k].sum()) for k in ks},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
