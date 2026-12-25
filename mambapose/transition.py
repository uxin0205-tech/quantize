"""E-1 direct layout. Decode once to FP32 for controlled operator comparisons."""
import hashlib

import numpy as np
import torch

SHAPES = [(1536, 32), (1152, 16), (1152, 16), (2304, 16)]
SOURCES = [
    "f02d5394983bdc55a3c05abd0d812ef21aaf7d288aca1af55dd14139e447d94c",
    "215299ab51d71f03f4f193ffa3ed2d548717beec8c15e178e4eb4540c47e1302",
    "cafb72fdb2848fce8dab93ad5dd8b3a2f8f9965d82f3938eca44775f79f03081",
    "4f18fbd2b253e9442516a02dd62b3372d56aad7e75d055ea3df6f1dc1a71e8c4",
]
EXPECTED = "62a462e540bbe2b3b494a72013274a5aedaf846c10f91c9b3229c53526d0dca9"


def encode_scan8(x):
    x = x.astype(np.float64)
    lo, hi = np.zeros(256), np.ones(256)
    for _ in range(32):
        z = (lo + hi) / 2
        below = (z + 0.1*z**48 + 0.1*z**192) / 1.2 < np.arange(256)/255
        lo, hi = np.where(below, z, lo), np.where(below, hi, z)
    table = ((lo+hi)/2).astype("<f4")
    table[[0, -1]] = [0, 1]

    def encode(v):
        c = table.astype(np.float64)
        return np.searchsorted((c[:-1] + c[1:])/2, v)

    ordered = np.sort(x)
    for _ in range(60):
        ids = encode(ordered)
        n = np.bincount(ids, minlength=256)
        sums = np.bincount(ids, weights=ordered, minlength=256)
        use = (n > 0) & (table > 0) & (table < 1)
        table[use] = sums[use] / n[use]

    codes = encode(x).astype("u1")
    blob = table.tobytes() + codes.tobytes()
    return blob


def decode_scan8(data):
    if len(data) != 123904 or hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Unexpected E-1 Scan8 payload")
    table = np.frombuffer(data, "<f4", 256)
    if not (table[0] == 0 and table[-1] == 1 and np.all(np.diff(table) > 0)):
        raise ValueError("Invalid E-1 codebook")
    return table[np.frombuffer(data, "u1", offset=1024)]


@torch.no_grad()
def substitute(model, variant, path):
    from scan_study.portable import blocks

    targets = [op._transition_nodes for op in blocks(model).values()]
    if [tuple(t.shape) for t in targets] != SHAPES:
        raise ValueError("Expected four direct E-1 ROMs in deployment order")
    rows = [t.detach().cpu().contiguous().numpy() for t in targets]
    for array, digest in zip(rows, SOURCES, strict=True):
        if array.dtype != np.dtype("<f4") or hashlib.sha256(array.tobytes()).hexdigest() != digest:
            raise ValueError("Runtime table does not match the original E-1 release")
    x = np.concatenate([v.ravel() for v in rows])
    if variant == "uniform8":
        y = (np.floor(x.astype(np.float64) * 255 + 0.5) / 255).astype("<f4")
    elif variant == "scan8":
        y = decode_scan8(path.read_bytes() if path else encode_scan8(x))
    else:
        raise ValueError(variant)
    offset = 0
    for t in targets:
        values = torch.from_numpy(y[offset:offset + t.numel()]).reshape_as(t)
        t.copy_(values)
        offset += t.numel()
    return {"rom": variant, "nodes": offset, "encoded_bytes": len(x) + (1024 if variant == "scan8" else 0),
            "node_rmse": float(np.sqrt(np.mean((y.astype(np.float64) - x) ** 2)))}
