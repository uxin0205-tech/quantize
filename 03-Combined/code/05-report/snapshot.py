"""Capture published indicators without copying user paths, run logs, images or weights."""

import base64
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[3]
Y, M, C = [BASE / s / "data" for s in ("01-YOLO", "02-MambaPose", "03-Combined")]
RUN = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / ".work/quantize"
) / "runs/final06/thesis"
Q, B, EXT = RUN / "review", RUN / "coordinates", RUN / "extension"


def read(f):
    return json.loads(f.read_bytes())


def rows(f):
    with f.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write(f, headers, values):
    with f.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(headers)
        w.writerows(values)


def select(src, dest, cols=None, cond=lambda r: True):
    vals = [r for r in rows(src) if cond(r)]
    keys = cols or list(vals[0])
    write(dest, keys, ([r[k] for k in keys] for r in vals))


def paired():
    columns = ["comparison", "1221", "1222", "1223", "delta", "coverage", "lo", "hi"]
    effects = read(Q / "03-crop/effects.json")
    write(
        Y / "paired.csv",
        columns,
        [
            [
                name,
                *effects[k]["per_seed"],
                effects[k]["delta"],
                97.5,
                *effects[k]["ci"],
            ]
            for k, name in [
                ("equal", "裁切尺度 − 等權"),
                ("shuffle", "裁切尺度 − 錯配"),
            ]
        ],
    )
    labels = {
        "xy": "同格座標",
        "oks": "同格 OKS",
        "joint": "關節敏感度",
        "scale": "人體尺度",
        "agree": "選格一致",
        "dual": "選格加座標",
        "low": "弱監督",
        "high": "強監督",
    }
    tests = []
    for k, name in labels.items():
        path = B / "effects" / (k + ".json")
        if path.is_file():
            a = read(path)["contrasts"]["vector"]
            tests.append(
                [
                    name + " − 向量",
                    *a["seeds"],
                    a["AP"]["difference"],
                    99.375,
                    *a["adjusted"],
                ]
            )
    write(M / "paired.csv", columns, tests)


def evidence():
    """Export the closed study from the exact archive embedded in the offline view."""
    audit = Q / "audit"
    raw = (audit / "study.zip").read_bytes()
    pdf = (audit / "summary.pdf").read_bytes()
    report = (RUN.parents[2] / "index.html").read_bytes()
    if any(base64.b64encode(blob) not in report for blob in (raw, pdf)):
        raise ValueError("The live page, archive and PDF are from different exports")
    files = {
        "01-YOLO": (
            Y,
            {
                "folds/scores": "holdout",
                "projection/scores": "projection",
                "projection/train": "projection-train",
                "geometry/effects": "annotated-effects",
            },
        ),
        "02-MambaPose": (
            M,
            {
                "oks/thresholds": "oks-thresholds",
                "oks/deltas": "oks-deltas",
                "oks/bands": "oks-bands",
            },
        ),
        "03-Combined": (
            C,
            {
                "checks/AP": "AP",
                "checks/QAT": "QAT",
                "checks/effects": "effects",
                "deployment/scores": "deployment",
                "cross/scores": "cross",
            },
        ),
    }
    with zipfile.ZipFile(audit / "study.zip") as z:
        seen = set()
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, path = line.split("  ")
            if path in seen or hashlib.sha256(z.read(path)).hexdigest() != digest:
                raise ValueError(path)
            seen.add(path)
        if seen != set(z.namelist()) - {"SHA256SUMS"} or len(seen) + 1 != len(
            z.namelist()
        ):
            raise ValueError("Incomplete archive")
        for name, (folder, mapping) in files.items():
            for src, dest in mapping.items():
                (folder / (dest + ".csv")).write_bytes(z.read(f"{name}/{src}.csv"))
            for src in z.namelist():
                if src.startswith(name + "/") and src.endswith(".svg"):
                    (folder.parent / "figures" / Path(src).name).write_bytes(
                        z.read(src)
                    )
        for src, dest in (("checks/checks", "validation"), ("delta/verified", "delta")):
            (C / (dest + ".json")).write_bytes(z.read("03-Combined/" + src + ".json"))
        extra = json.loads(z.read("03-Combined/supplement/queue.json"))
    if extra != read(Q / "followup/queue.json") or extra["state"] != "finished":
        raise ValueError("Mismatched follow-up queue")
    fields = ["id", "status", "start", "end", "elapsed", "exit_code", "sha256"]
    write(C / "followup.csv", fields, ([r[k] for k in fields] for r in extra["jobs"]))
    (C.parent / "summary.pdf").write_bytes(pdf)
    (C / "study.zip").write_bytes(raw)
    (BASE / "index.html").write_bytes(report)
    return {
        "updated": extra["updated"],
        "counts": dict(Counter(r["status"] for r in extra["jobs"])),
        "active": extra["active"],
    }


def main():
    q = read(Q / "04-main/queue.json")
    if (
        len(q["jobs"]) != 164
        or q["active"]
        or sum(q["counts"].get(k, 0) for k in ("done", "reused")) != 164
    ):
        raise ValueError("The 1227 export requires a complete main queue")
    extra = evidence()
    write(
        C / "progress.csv",
        ["id", "status", "after"],
        ([r["id"], r["status"], " ".join(r["after"])] for r in q["jobs"]),
    )
    counts = q["counts"]
    (C / "snapshot.json").write_text(
        json.dumps(
            {
                "updated": q["updated"],
                "counts": counts,
                "followup": extra,
                "active": q["active"],
                "protocol": "system 6080a77, COCO val2017, 5000, B1, Joint4, conf >= 0.25",
            },
            indent=2,
        )
        + "\n"
    )
    print(q["updated"], q["active"], counts)
    for src, dest in [
        ("scores", "crop-scores"),
        ("geometry", "geometry"),
        ("paths", "geometry-replay"),
    ]:
        select(Q / "03-crop" / (src + ".csv"), Y / (dest + ".csv"))
    select(B / "scores.csv", M / "coordinate-scores.csv", cond=lambda r: bool(r["AP"]))
    for k in ("joints", "epochs"):
        select(B / (k + ".csv"), M / (k + ".csv"))
    paired()
    for k in ("transfer", "transfer-scores", "crowds-effects"):
        if (EXT / (k + ".csv")).is_file():
            select(EXT / (k + ".csv"), C / (k + ".csv"))
    select(EXT / "stream/timing.csv", C / "video.csv")
    times = []
    for tag in ("s16", "m04"):
        p = read(Q / "02-lut" / (tag + "-timing.json"))
        for k in ("raw", "delta"):
            values = [median(t) for _, key, t in p["rounds"] if key == k]
            if len(values) != 4:
                raise ValueError(tag)
            times.append([tag, k, *values, median(values)])
    write(
        C / "lut-time.csv",
        [
            "model",
            "method",
            "round1_ms",
            "round2_ms",
            "round3_ms",
            "round4_ms",
            "median_ms",
        ],
        times,
    )
    for f in [Q / "03-crop/effects.json", Q / "03-crop/paths.json"]:
        (Y / f.name).write_bytes(f.read_bytes())


if __name__ == "__main__":
    main()
