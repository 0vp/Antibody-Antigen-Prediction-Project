"""Freeze official membership and choose validation by complete release groups."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def make_splits(source: Path, output: Path, seed: int = 230224) -> list[dict]:
    with source.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if "PROTEIN" in r["agtypes"].split("/")]
    groups = defaultdict(list)
    for row in rows:
        if row["ab_ag_split"] == "train":
            groups[row["ab_ag_cluster"]].append(row)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    target = round(sum(map(len, groups.values())) * 0.1)
    # Two-dimensional group subset sum: example count and X-ray count.
    states = [0] * (target + 1)
    states[0] = 1
    history = [states.copy()]
    for group in order:
        weight = len(groups[group])
        xrays = sum(r["method"] == "XRAY" for r in groups[group])
        for total in range(target - weight, -1, -1):
            states[total + weight] |= states[total] << xrays
        history.append(states.copy())
    total = max(i for i, bits in enumerate(states) if bits)
    desired_xray = round(
        total
        * sum(r["method"] == "XRAY" for group in groups.values() for r in group)
        / sum(map(len, groups.values()))
    )
    xray = min(
        (i for i in range(total + 1) if (states[total] >> i) & 1),
        key=lambda i: (abs(i - desired_xray), i),
    )
    validation = set()
    for i in range(len(order), 0, -1):
        if (history[i - 1][total] >> xray) & 1:
            continue
        group = order[i - 1]
        validation.add(group)
        total -= len(groups[group])
        xray -= sum(r["method"] == "XRAY" for r in groups[group])
    assert total == 0 and xray == 0
    for row in rows:
        row["split"] = (
            "test"
            if row["ab_ag_split"] == "test"
            else ("validation" if row["ab_ag_cluster"] in validation else "train")
        )
    output.mkdir(parents=True, exist_ok=True)
    for split in ["train", "validation", "test"]:
        (output / f"{split}.txt").write_text(
            "".join(r["INSTANCE"] + "\n" for r in rows if r["split"] == split)
        )
    report = {
        "seed": seed,
        "target_validation_examples": target,
        "counts": dict(Counter(r["split"] for r in rows)),
        "validation_groups": sorted(validation),
        "method": "seeded whole-group subset sum balanced on XRAY/EM",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "composition": {
            s: dict(Counter(r["method"] for r in rows if r["split"] == s))
            for s in ["train", "validation", "test"]
        },
        "largest_train_source_groups": sorted([len(v) for v in groups.values()], reverse=True)[:10],
    }
    (output / "allocation.json").write_text(json.dumps(report, indent=2) + "\n")
    return rows
