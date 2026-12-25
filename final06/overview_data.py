"""Audit and join measured series. No access to the GPU or to live training state."""

import csv
from collections import Counter

import numpy as np

from adaptive.stream_decode import HEADER, LENS, expand, header_of

from .method_plan import LAB, MPROFILES, SYSTEM, YPROFILES
from .method_results import LABELS, exact, experiments
from .protocol import COMMIT, PUB, ROOT, RUN, SOURCE, ZONES, read, sha
from .system_eval import lock, scoring
from .system_plan import POSES
from .system_stats import DRAWS, SEED, pack, statistic

OUT = RUN / "overview"
Y_TAGS = {
    "w8": "全 W8",
    "balanced": "平衡版",
    "compact": "精簡版 T4",
    "research": "研究版",
    "reference": "固定原始人框",
    **{k: LABELS[k] for k in YPROFILES},
}
M_TAGS = {
    "w8": "全 W8",
    "w6467": "平衡版 6467",
    "w5447": "精簡版 5447",
    "w4447": "小型版 4447",
    "lsq4": "LSQ4",
    "uniform4": "均勻 W4",
    "feature4": "特徵加權 F4",
    "table4": "分區碼表 T4",
    "bit-combined": "SS2D 時間校正",
    "parent": "3 位元訓練起點",
    "vector": "3 位元向量 QAT",
    "fit-pair": "骨幹與 SS2D 合訓",
    "spatial": "3 位元距離加權",
    "rolled": "3 位元錯位對照",
    "previous": "先前 3 位元 QAT",
    "qa_x": "3 位元方向校正",
    **{k: LABELS[k] for k in MPROFILES},
}
M_TAGS["mchoice"] = "T4／F4／T4／W8"
Y_TAGS.update(
    {
        "ygate": "門檻加權框座標",
        "yequal": "等權框座標",
        "yroll": "錯位加權框座標",
        "yfour": "四區 T4",
        "ylut": "精簡版查表壓縮",
    }
)
STAGES = [
    ("主佇列", RUN),
    ("單區分析", RUN / "aligned"),
    ("第一輪系統", SYSTEM),
    ("第二輪系統", LAB),
]
REF = "reference"


def ensure(condition, *details):
    if not condition:
        raise ValueError(details)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def relative(path):
    return str(path.relative_to(ROOT))


def number(text):
    if isinstance(text, str) and text:
        try:
            return int(text) if text.isdigit() else float(text)
        except ValueError:
            pass
    return text


def audit_jobs():
    stage_rows = []
    jobs = []
    for label, d in STAGES:
        q = read(d / "queue.json")
        statuses = Counter(j["status"] for j in q["jobs"])
        ensure(
            statuses == q["counts"]
            and set(statuses) <= {"done", "reused"}
            and not q["running"],
            label,
            statuses,
        )
        for j in q["jobs"]:
            paths = [ROOT / p for p in j["outputs"]]
            ensure(all(p.is_file() and p.stat().st_size for p in paths), j["id"])
            jobs.append(
                [
                    label,
                    j["id"],
                    j["model"],
                    "完成" if j["status"] == "done" else "沿用",
                    j.get("start", ""),
                    j.get("end", ""),
                    j["command"],
                    " | ".join(j["outputs"]),
                ]
            )
        stage_rows.append(
            [
                label,
                len(q["jobs"]),
                statuses["done"],
                statuses["reused"],
                q["started"],
                q["updated"],
                relative(d / "queue.json"),
            ]
        )
    return stage_rows, jobs


def model(tag, label, item):
    from .system_pose import runtime

    if label in (*YPROFILES, *MPROFILES):
        folder = LAB / "models" / label / "runtime"
    else:
        folder = PUB / "06-s16" if tag == "s16" else runtime(label)
    spec = read(folder / "fixtures.json")
    name = spec["profiles"][label]["weight"]
    path = folder / "models" / (name + ".qms")
    ensure(
        sha(path) == item["qms"] == spec["files"][name]
        and path.stat().st_size == item["bytes"]
        and sha(folder / "SHA256SUMS") == item["manifest"],
        "model",
        path,
    )
    with path.open("rb") as f:
        hdr = HEADER.unpack(f.read(HEADER.size))
        meta = expand(f.read(hdr[-3]))
    idx = header_of(meta[LENS.size : LENS.size + LENS.unpack_from(meta)[0]])
    policy = idx["region_policy"]
    ensure(
        idx["release_or_addon_sha256"] == SOURCE[tag][1]
        and tuple(policy) == ZONES[tag]
        and not idx["allow_tail"]
        and {v[1] for v in idx["arrays"]} <= {"|i1", "<i2"},
        path,
    )
    if tag == "s16":
        bits = {
            "w8": "8888",
            "balanced": "7477",
            "research": "6656",
            "yfour": "4444",
        }.get(label, "6466")
    else:
        bits = "4448" if label in MPROFILES else POSES[label][0].replace("／", "")
    ensure(len(bits) == 4 and bits.isdigit(), label, bits)
    if any(
        m in ("sd4", "lssd4", "lsq4", "w4", "t4", "f4", "m4") and n != "4"
        for m, n in zip(policy.values(), bits, strict=True)
    ):
        raise ValueError((label, policy, bits))
    return {
        "tag": tag,
        "id": label,
        "label": (Y_TAGS if tag == "s16" else M_TAGS)[label],
        "bits": "/".join(bits),
        "key": "_".join(policy.values()),
        "bytes": item["bytes"],
        "hash": item["qms"],
        "manifest": item["manifest"],
        "path": relative(path),
    }


def system_runs():
    ensure(lock() == read(SYSTEM / "sources.json"), "Source changed", COMMIT)
    origin = sha(SYSTEM / "sources.json")
    initial = read(SYSTEM / "paired.json")
    latest = read(LAB / "paired.json")
    ensure(latest["exact"] == exact() and not latest["missing"], "Exact comparison")
    ensure(
        all((s["seed"], s["draws"]) == (SEED, DRAWS) for s in (initial, latest)),
        "Bootstrap protocol",
    )
    names = list(dict.fromkeys([*initial["matches"], *latest["hashes"]]))
    ensure(
        names[0] == REF
        and len(names) == 46
        and set(names) == {d.name for d in (SYSTEM / "scores").iterdir() if d.is_dir()},
        "Coverage",
    )
    ysets, msets, proofs, results, draws, points, joints = {}, {}, {}, {}, {}, {}, []
    weighted = scoring()[1].weighted_ap
    new = set(experiments())
    for name in names:
        folder = SYSTEM / "scores" / name
        ev = SYSTEM / "reference.json" if name == REF else folder / "proof.json"
        p = read(ev)
        s = p["scores"]
        arr, _, obs, digest = pack(name, weighted)
        if name == REF:
            ids, gt = arr["image_ids"], arr["gt"]
        ensure(
            np.array_equal(ids, arr["image_ids"]) and np.array_equal(gt, arr["gt"]),
            name,
            "pair order",
        )
        f1 = 200 * s["TP"] / (2 * s["TP"] + s["FP"] + s["FN"])
        ensure(abs(f1 - obs[1]) < 1e-7 and p["source"] == origin, name, "F1 or source")
        for ledger, field in [
            (initial["matches"], "first"),
            (latest["hashes"], "second"),
        ]:
            if name in ledger:
                ensure(ledger[name] == digest, name, field, "matches")
        draws[name] = np.load(
            SYSTEM / "resampling" / f"{name}-{digest}-{SEED}-{DRAWS}.npy",
            allow_pickle=False,
        )
        ensure(
            draws[name].shape == (DRAWS, 2) and np.isfinite(draws[name]).all(),
            name,
            "draws",
        )
        points[name] = obs
        base = points[REF]
        compare = statistic(obs - base, draws[name] - draws[REF])
        for ledger in [initial["vs_system"], latest["vs_ref"]]:
            if name in ledger:
                ensure(compare == ledger[name], name, "paired CI")
        per_joint = records(folder / "s16-m04-joints.csv")
        ensure(
            len(per_joint) == 21 and len({q["joint"] for q in per_joint}) == 21,
            "per joint",
            name,
        )
        for j in per_joint:
            if j["joint"] in {"all", "arms", "elbows", "wrists"}:
                ensure(
                    abs(float(j["PCK_all"]) - s[j["joint"]]) < 1e-8,
                    "PCK",
                    name,
                    j["joint"],
                )
            joints.append([name, *map(number, j.values())])

        y, m = p.get("s16", "source"), p.get("m04", "source")
        elements = 0
        if name != REF:
            ensure(
                name == y + "-" + m
                and p["inputs"] == sha(SYSTEM / "crops" / y / "proof.json")
                and sha(folder / "machine.json") == p["machine"]
                and p["batch"] == 1
                and p["joint_group"] == 4
                and p["kernels"] > 0,
                name,
                "B1",
            )
            if m not in msets:
                msets[m] = model("m04", m, p)
            ensure(
                msets[m]["hash"] == p["qms"]
                and msets[m]["manifest"] == p["manifest"]
                and msets[m]["bytes"] == p["bytes"],
                name,
            )
            if y != REF:
                if y not in ysets:
                    det = SYSTEM / "detections" / y
                    d = read(det / "proof.json")
                    ensure(
                        d["source"] == origin
                        and d["images"] == 5000
                        and d["threshold"] == 0.25
                        and d["batch"] == 1
                        and d["profile"] == y
                        and not d["with_fp_opcode"]
                        and d["kernels"] > 0
                        and sha(det / "boxes.json")
                        == d["boxes_sha256"]
                        == read(SYSTEM / "crops" / y / "proof.json")["boxes"],
                        "detector",
                        y,
                    )
                    for key, h in d["shapes"].items():
                        ensure(sha(det / "shapes" / (key + ".json")) == h, y, key)
                    ysets[y] = model("s16", y, d)
                    proofs[y] = d
                ensure(proofs[y]["boxes"] == s["boxes"], name)
                elements = proofs[y]["bytes"] + p["bytes"]
        typ = (
            "官方"
            if name == REF
            else ("固定原框" if y == REF else ("第二輪" if name in new else "第一輪"))
        )
        if name in new:
            if y == "compact":
                typ += "・換 M04"
            elif m == "w6467":
                typ += "・換 S16"
            else:
                typ += "・雙模型"
        results[name] = {
            "id": name,
            "group": typ,
            "y": y,
            "m": m,
            **{k: v for k, v in s.items() if k != "code"},
            "bytes": elements or None,
            "dAP": float(obs[0] - base[0]),
            "dF1": float(obs[1] - base[1]),
            "lo": compare["AP"]["CI95"][0] if name != REF else None,
            "hi": compare["AP"]["CI95"][1] if name != REF else None,
            "proof": relative(ev),
            "match_sha": digest,
            "kernels": p.get("kernels"),
            "fp": p.get("with_fp_opcode"),
        }
    both = [x for x in results.values() if x["bytes"]]
    ensure(
        len(both) == 43 and len(new) == 23 and len(joints) == 46 * 21,
        "wrong protocol counts",
    )
    best = -1
    for r in sorted(both, key=lambda v: (v["bytes"], -v["AP"])):
        r["front"] = r["AP"] > best
        r["saving"] = 100 * (1 - r["bytes"] / results["w8-w8"]["bytes"])
        best = max(r["AP"], best)
    contrasts = {}
    for i, a in enumerate(names):
        for b in names[:i]:
            contrasts[a + " / " + b] = statistic(
                points[a] - points[b], draws[a] - draws[b]
            )

    def difference(a, b):
        return statistic(points[a] - points[b], draws[a] - draws[b])

    focal = {}
    for name, r in initial["method_effects"].items():
        a, b = ["compact-" + k for k in name.split(" minus ")]
        ensure(r == difference(a, b), name)
        focal[a + " / " + b] = r
    for name, r in latest["pairs"].items():
        ensure(r == difference(*name.split(" / ")), name)
        focal[name] = r
    for a, b in [
        ("w8-w6467", "balanced-w6467"),
        ("balanced-w6467", "w8-w8"),
        ("balanced-w6467", "compact-w6467"),
        ("yequal-w6467", "compact-w6467"),
        ("yequal-w6467", "balanced-w6467"),
        ("compact-w6467", "ynf4-w6467"),
        ("compact-mvector", "compact-table4"),
        ("compact-mvector", "compact-mchoice"),
        ("compact-mscan", "compact-msd4"),
        ("compact-mvector", "compact-w5447"),
        ("compact-qa_x", "compact-vector"),
        ("ygate-mvector", "compact-mstart"),
    ]:
        focal[a + " / " + b] = difference(a, b)
    return {
        "runs": results,
        "y": ysets,
        "m": msets,
        "joints": joints,
        "pairs": focal,
        "all_pairs": contrasts,
        "interaction": {
            k: initial[k] for k in ("s16_only", "m04_only", "combined", "interaction")
        },
        "exact": latest["exact"],
    }


if __name__ == "__main__":
    data = system_runs()
    print(
        "Verified score files",
        len(data["runs"]),
        len(data["y"]),
        len(data["m"]),
        len(data["joints"]),
    )
    print("Queues", audit_jobs()[0])
