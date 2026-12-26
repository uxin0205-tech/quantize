"""Capture published indicators without copying user paths, run logs, images or weights."""

import csv
import json
import sys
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


def main():
    q = read(Q / "04-main/queue.json")
    if len(q["jobs"]) != 164:
        raise ValueError("Different plan")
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
