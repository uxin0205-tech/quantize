"""Restore the deployed S16 weights and evaluate the complete BBAT/MLB ranking."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from adaptive.stream_decode import recover
from bitstorage import load_fields

from .method_sweep import LAB
from .protocol import PUB, ROOT, RUN, SOURCE, read, sha, write
from .system_catalog import rows, write_csv
from .system_eval import HERE

OUT = RUN / "thesis/extension"
NAMES = ("compact", "ygate", "yequal", "yroll", "ylut", "research")
BASELINE = RUN / "s16/formal/p6_t4_t6_z1fp.json"
TABLE = ROOT / "results/03-System/data.csv"
FIELDS = ("球 AP", "球棒 AP", "MLB 球 F1")


def restore(name, dest):
    from .runtime import verify_tree

    if name not in NAMES:
        raise ValueError(name)
    if name in ("compact", "research"):
        root = PUB / "06-s16"
        meta = read(RUN / "s16/reduction.json")["models"][name]
    else:
        bundle = LAB / "models" / name
        root = bundle / "runtime"
        details = read(bundle / "model.json")
        meta = dict(details["reduction"], key=details["key"])
        if details["anchored"] != (name == "ylut"):
            raise ValueError("Wrong LUT variant")
    verify_tree(root)
    det = read(HERE / "detections" / name / "proof.json")
    model = root / "models" / (name + ".qms")
    if (
        det["profile"] != name
        or det["with_fp_opcode"]
        or det["qms"] != sha(model)
        or det["manifest"] != sha(root / "SHA256SUMS")
        or det["source"] != sha(HERE / "sources.json")
    ):
        raise ValueError("Not the evaluated YOLO detector")
    for file, blob in recover(model.read_bytes()).items():
        (dest / file).write_bytes(blob)
    index = read(dest / "index.json")
    if (
        index["release_or_addon_sha256"] != SOURCE["s16"][1]
        or index["allow_tail"]
        or index["payload_sha256"] != meta["sha256"]
    ):
        raise ValueError("Unexpected S16 weights")
    return {
        "key": meta["key"],
        "single_class_sha256": meta["sha256"],
        "qms": det["qms"],
    }


def compare_weights():
    """Diagnose shared inputs without assigning an unmeasured score."""
    output = {}
    for name in NAMES:
        with TemporaryDirectory() as d:
            folder = Path(d)
            report = restore(name, folder)
            index = read(folder / "index.json")
            weights = load_fields(folder, index)
            keys = {e["key"]: e["name"] for e in index["entries"]}
            fields = {}
            for k, arr in weights.items():
                entry, attr = k.split("_", 1)
                fields[keys[entry], attr] = (
                    arr.dtype.str,
                    arr.shape,
                    hashlib.sha256(arr).digest(),
                )
            if name == "compact":
                baseline = fields
            changed = sorted(
                {
                    k[0]
                    for k in baseline.keys() | fields.keys()
                    if baseline.get(k) != fields.get(k)
                }
            )
            if name in ("ygate", "yequal", "yroll") and (
                not changed or any(".detect_head." not in k for k in changed)
            ):
                raise ValueError((name, "Unexpected shared-layer modification"))
            if name == "ylut" and (
                changed or report["qms"] != output["compact"]["qms"]
            ):
                raise ValueError(
                    "Compressed LUT variant is not a weight-matched control"
                )
            report.update(changes=changed, anchored=name == "ylut")
            output[name] = report
    return output


def evaluate(name):
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    import torch

    from archive import setup_env
    from infer import IntegersOnly, network
    from score_integer import s16

    from .anchored_table import compact

    setup_env("s16")
    torch.manual_seed(1221)
    with torch.inference_mode(), TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        row = restore(name, folder)
        tag, net = network(folder)
        if tag != "s16" or net.unused:
            raise ValueError("Incompatible graph")
        if name == "ylut":
            net.logistic = compact(net.logistic)
        for task, split, total in (("bbat", "formal-val", 683), ("mlb", "test", 408)):
            digest = hashlib.sha256()
            guard = IntegersOnly()

            def forward(pixels, tasks, digest=digest, guard=guard):
                with guard:
                    out = net(pixels, tasks=tasks)
                digest.update(out["pose"].cpu().numpy().tobytes())
                return out

            args = SimpleNamespace(
                split=split, batch=8, integer_only=True, out=folder, limit=None
            )
            scores = s16(forward, args)
            if scores["images"] != total or not guard.ops:
                raise ValueError("Incomplete formal scoring")
            row[task] = scores
            row[task + "_outputs"] = digest.hexdigest()
    if name == "compact":
        reference = read(BASELINE)
        if any(row[k] != v for k, v in reference.items()):
            raise ValueError("Control does not reproduce the archived formal metrics")
    write(OUT / "baseball" / (name + ".json"), row)


def merge():
    records = {name: read(OUT / "baseball" / (name + ".json")) for name in NAMES}
    source = list(rows(TABLE))
    updated = []
    for r in source:
        if r["組合 ID"] == "reference":
            continue
        pf = read(ROOT / r["分數證據"])
        name = pf["s16"]
        if not r["球 AP"]:
            row = records[name]
            if (
                row["key"] != r["YOLO 配置"]
                or row["qms"] != read(HERE / "detections" / name / "proof.json")["qms"]
            ):
                raise ValueError("Wrong YOLO score link")
            values = [
                row["bbat"]["ball_ap"]["AP50_95"],
                row["bbat"]["bat_ap"]["AP50_95"],
                row["mlb"]["ball"]["f1"],
            ]
            r.update(dict(zip(FIELDS, (100 * v for v in values), strict=True)))
            updated.append(r["組合 ID"])
        if not all(r[k] for k in FIELDS):
            raise ValueError("Missing baseball metrics")
    if len(updated) != 8 or len(source) != 69:
        raise ValueError("Unexpected 1224 roster")
    same = {
        n: all(
            r[t + "_outputs"] == records["compact"][t + "_outputs"]
            for t in ("bbat", "mlb")
        )
        for n, r in records.items()
    }
    write_csv(
        OUT / "system-baseball.csv", list(source[0]), (list(r.values()) for r in source)
    )
    write(
        OUT / "baseball.json",
        {
            "added": updated,
            "same_outputs_as_compact": same,
            "csv": sha(OUT / "system-baseball.csv"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=(*NAMES, "merge"))
    model = parser.parse_args().model
    merge() if model == "merge" else evaluate(model)
