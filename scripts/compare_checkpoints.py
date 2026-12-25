"""Compare every saved value on CPU, amortizing metadata reads over bounded batches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import TensorStorageMetadata


def same(a, b):
    # Dataloader state can contain nested tensors and NumPy arrays.
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def batches(metadata, limit=128 * 1024**2):
    # A single large tensor can exceed the limit. Read it alone.
    keys, size = [], 0
    for key in sorted(metadata):
        spec = metadata[key]
        nbytes = 0
        if isinstance(spec, TensorStorageMetadata):
            nbytes = spec.size.numel() * spec.properties.dtype.itemsize
        if keys and (size + nbytes > limit or len(keys) == 512):
            yield keys
            keys, size = [], 0
        keys.append(key)
        size += nbytes
    if keys:
        yield keys


def load_batch(reader, metadata, keys):
    state = {}
    for key in keys:
        spec = metadata[key]
        state[key] = (
            torch.empty(spec.size, dtype=spec.properties.dtype)
            if isinstance(spec, TensorStorageMetadata)
            else None
        )
    dcp.load(state, storage_reader=reader, planner=dcp.DefaultLoadPlanner(allow_partial_load=True))
    return state


def compare(left, right):
    readers = [dcp.FileSystemReader(str(path)) for path in (left, right)]
    metadata = [reader.read_metadata().state_dict_metadata for reader in readers]
    if metadata[0].keys() != metadata[1].keys():
        raise ValueError("Checkpoint state keys differ.")
    tensors = 0
    differences = []
    for key, spec in metadata[0].items():
        other = metadata[1][key]
        if type(spec) is not type(other):
            raise ValueError(f"Checkpoint state types differ: {key}")
        if isinstance(spec, TensorStorageMetadata):
            tensors += 1
            if spec.size != other.size or spec.properties.dtype != other.properties.dtype:
                raise ValueError(f"Checkpoint tensor shape or dtype differs: {key}")

    for keys in batches(metadata[0]):
        a, b = [load_batch(reader, specs, keys) for reader, specs in zip(readers, metadata)]
        for key in keys:
            if same(a[key], b[key]):
                continue
            if isinstance(metadata[0][key], TensorStorageMetadata):
                delta = (a[key].float() - b[key].float()).abs()
                differences.append({"key": key, "max_absolute_error": float(delta.max())})
                del delta
            else:
                differences.append({"key": key, "non_tensor_state_differs": True})
        del a, b
    return {
        "left": str(left),
        "right": str(right),
        "tensors_checked": tensors,
        "non_tensor_values_checked": len(metadata[0]) - tensors,
        "exact_match": not differences,
        "differences": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["exact_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
