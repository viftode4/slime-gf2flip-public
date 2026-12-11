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
        if all(np.isnan(column[start:end]).all() for column in operation_columns):
            counts["missing_operation_runs"] += 1
            continue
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
    if len(ordered) != 1539:
        return receipt | {"status": "unexpected_cell_count"}
    selected = ordered
    accuracies = frame[METRICS[0]].to_numpy(copy=False)
    runtimes = frame[METRICS[1]].to_numpy(copy=False)
    A = np.zeros((len(selected), 200), np.float64); C = np.zeros_like(A)
    for k, cell in enumerate(selected):
        _, _, start, end = eligible[cell]
        epoch_order = np.argsort(epoch_values[epochs[start:end]])
        acc = accuracies[start:end][epoch_order]
        clock = runtimes[start:end][epoch_order]
        if (not np.isfinite(acc).all() or (acc < 0).any() or (acc > 100).any()
                or not np.isfinite(clock).all() or clock[0] <= 0 or (np.diff(clock) <= 0).any()):
            raise ValueError("selected run has invalid validation accuracy or cumulative runtime")
        A[k] = acc; C[k] = clock
    np.savez_compressed("jahs-b.npz", cells=np.array(selected, np.int8), acc=A, clock=C)
    receipt.update(status="ready_for_replay_B", cohorts=307,
                   npz_sha256=hashlib.sha256(open("jahs-b.npz","rb").read()).hexdigest(),
                   selection_sha256=digest([(cell, eligible[cell][1]) for cell in selected]).hex())
    return receipt


def load_mapped(path):
    """Unpickle with every large bytes object served as a zero-copy view of a memory map."""
    import io, mmap, pickle
    handle = open(path, "rb")
    mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mapped)

    class Source(io.RawIOBase):
        position = 0
        def readable(self): return True
        def read(self, n=-1):
            if n is None or n < 0: n = len(view) - self.position
            start, self.position = self.position, min(len(view), self.position + n)
            chunk = view[start:self.position]
            return chunk if n > 100_000_000 else bytes(chunk)
        def readinto(self, buffer):
            chunk = self.read(len(buffer)); buffer[:len(chunk)] = chunk; return len(chunk)
        def readline(self):
            end = mapped.find(b"\n", self.position); end = len(view) - 1 if end < 0 else end
            return self.read(end + 1 - self.position)
        def tell(self): return self.position

    class Loader(pickle._Unpickler):
        def find_class(self, module, name):
            if module == "pandas.core.indexes.numeric" and name in ("Int64Index", "UInt64Index", "Float64Index"):
                module, name = "pandas.core.indexes.base", "Index"
            found = super().find_class(module.replace("numpy.core.", "numpy._core."), name)
            if (module, name) == ("pandas.core.internals.blocks", "new_block"):
                from pandas._libs.internals import BlockPlacement
                def new_block(values, placement, **kw):
                    if isinstance(placement, slice):
                        placement = BlockPlacement(placement)
                    return found(values, placement, **kw)
                return new_block
            return found

    return Loader(Source()).load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("exclusion", type=Path)
    args = parser.parse_args()
    excluded = set(map(tuple, json.loads(args.exclusion.read_text())["excluded_jahs_op_indices"]))
    if len(excluded) != 10192 or any(len(cell) != 6 or any(op not in range(5) for op in cell)
                                    for cell in excluded):
        raise ValueError("invalid frozen exclusion")
    frame = load_mapped(args.archive)
    receipt = screen(frame, excluded)
    receipt["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
