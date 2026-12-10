"""Measure the raw JAHS import and emit structural counts without trajectory values."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource

import numpy as np
import pandas as pd

NAMESPACE = b"slime-jahs-fashion-transfer-v1\0"
INDEX = ["taskid", "model_idx", "Epoch"]
OPERATIONS = [("model_config", f"Op{i}") for i in range(1, 7)]
METRICS = [("valid", "acc"), ("diagnostic", "runtime")]
EXPECTED_EPOCHS = np.arange(1, 201)


def digest(key):
    return hashlib.sha256(NAMESPACE + json.dumps(key, separators=(",", ":")).encode()).digest()


def screen(frame, excluded):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("archive object is not a DataFrame")
    if list(frame.index.names) != INDEX or frame.columns.nlevels != 2 or not frame.columns.is_unique:
        raise ValueError(f"unrecognized axes: index={frame.index.names}, column_levels={frame.columns.nlevels}")
    missing = set(OPERATIONS + METRICS).difference(frame.columns)
    if missing:
        raise ValueError(f"required columns absent: {sorted(missing)}")

    tasks, models, epochs = frame.index.codes
    if any((codes < 0).any() for codes in frame.index.codes):
        raise ValueError("missing run identity or epoch")
    boundaries = np.flatnonzero((tasks[1:] != tasks[:-1]) | (models[1:] != models[:-1])) + 1
    runs = set()
    eligible = {}
    counts = Counter()
    operation_columns = [frame[column].to_numpy(copy=False) for column in OPERATIONS]
    epoch_values = frame.index.levels[2].to_numpy(copy=False)
    for start, end in zip(np.r_[0, boundaries], np.r_[boundaries, len(frame)]):
        if start == end:
            continue
        run = (int(frame.index.levels[0][tasks[start]]), int(frame.index.levels[1][models[start]]))
        if run in runs:
            raise ValueError("noncontiguous run or colliding raw run identity")
        runs.add(run)
        run_epochs = epoch_values[epochs[start:end]]
        if len(set(run_epochs)) != len(run_epochs):
            raise ValueError("duplicate epoch in raw run")
        values = [column[start] for column in operation_columns]
        if any(value not in range(5) for value in values):
            raise ValueError("invalid cell operation")
        if any(not (column[start:end] == value).all()
               for column, value in zip(operation_columns, values)):
            raise ValueError("cell identity changed within run")
        cell = tuple(int(value) for value in values)
        if cell in excluded:
            counts["excluded_nas_runs"] += 1
            continue
        if not np.array_equal(np.sort(run_epochs), EXPECTED_EPOCHS):
            counts["incomplete_or_other_horizon"] += 1
            continue
        counts["eligible_runs"] += 1
        candidate = (digest(run), run, start, end)
        if cell not in eligible or candidate < eligible[cell]:
            eligible[cell] = candidate

    ordered = sorted(eligible, key=lambda cell: (digest(cell), cell))
    receipt = {"rows": len(frame), "raw_runs": len(runs), "counts": dict(counts),
               "eligible_cells": len(ordered), "required_cells": 2000}
    if len(ordered) < 2000:
        return receipt | {"status": "insufficient_cells"}
    selected = ordered[:2000]
    accuracies = frame[METRICS[0]].to_numpy(copy=False)
    runtimes = frame[METRICS[1]].to_numpy(copy=False)
    for cell in selected:
        _, _, start, end = eligible[cell]
        epoch_order = np.argsort(epoch_values[epochs[start:end]])
        acc = accuracies[start:end][epoch_order]
        clock = runtimes[start:end][epoch_order]
        if (not np.isfinite(acc).all() or (acc < 0).any() or (acc > 100).any()
                or not np.isfinite(clock).all() or clock[0] <= 0 or (np.diff(clock) <= 0).any()):
            raise ValueError("selected run has invalid validation accuracy or cumulative runtime")
    receipt.update(status="ready_for_replay", cohorts=400,
                   selection_sha256=digest([(cell, eligible[cell][1]) for cell in selected]).hex())
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("exclusion", type=Path)
    args = parser.parse_args()
    excluded = set(map(tuple, json.loads(args.exclusion.read_text())["excluded_jahs_op_indices"]))
    if len(excluded) != 10192 or any(len(cell) != 6 or any(op not in range(5) for op in cell)
                                    for cell in excluded):
        raise ValueError("invalid frozen exclusion")
    frame = pd.read_pickle(args.archive, compression="gzip")
    receipt = screen(frame, excluded)
    receipt["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
