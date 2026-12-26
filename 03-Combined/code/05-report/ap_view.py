"""Publish only full fixed-detection M04 AP. Keep training diagnostics out of the score table."""

import csv
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .layer_plan import BITS, CONTROLS, FIRST, HERE, LAYERS, NAMES, NEW, RELEASED, STUDY
from .protocol import RUN, original, read, sha


def atomic(path, text):
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def description(label):
    if label in RELEASED:
        return RELEASED[label]
    if label in CONTROLS:
        return CONTROLS[label][0], "4／4／4／8"
    if label == "feature4":
        return "依輸入特徵的重要性加權", "4／4／4／8"
    if label.startswith("bit-"):
        title, key = BITS[label[4:]]
        return title, "／".join(m[-1] for m in key.split("_"))
    region = label[4:]
    if region == "pair":
        picked = LAYERS / "pair_choice.json"
        title = "合訓初篩表現最好的兩區"
        if picked.exists():
            title = "、".join(NAMES[z] for z in read(picked)["regions"]) + "合訓"
        return title, "3／3／3／8"
    label = NAMES[region]
    return "只訓練" + (" " if label[0].isascii() else "") + label, "3／3／3／8"


def rows():
    ref = read(HERE / "reference71.json")
    if (ref["images"], ref["crops"]) != (5000, 104125):
        raise ValueError("Wrong COCO reference")
    values = {}
    for label, record in ref["rows"].items():
        values["old-" + label] = (label, record["bytes"], record["scores"], "先前實測")
    for label in [*FIRST, *NEW]:
        primary = label in FIRST
        root = STUDY if primary else LAYERS / label.split("-")[0]
        status = "待評分"
        if (
            not primary
            and label.startswith("fit-")
            and not (LAYERS / (label[4:] + ".json")).exists()
        ):
            status = "待訓練"
        encoding = root / "encoding.json"
        entry = read(encoding)[label]["raw"] if encoding.exists() else None
        scores = {}
        evidence = root / "evidence" / (label + ".json")
        passed = evidence if primary else root / "audited" / (label + ".json")
        if passed.exists():
            folder = root / "formal" / label / "coco"
            result = read(folder / "scores.json")
            r = result["results"]
            check = read(evidence)
            if not (
                result["split"] == "val"
                and result["model"] == "m04"
                and r["images"] == 5000
                and r["crops"] == 104125
                and result["matches"] == sha(folder / "integer.matches.npz")
                and check["crop_ids"] == result["crop_ids"] == ref["crop_ids"]
                and check["identity"] == [result["identity"], result["lock"]]
                and result["payload_sha256"] == entry["payload_sha256"]
                and (primary or read(passed)["membership"] == ref["membership"])
            ):
                raise ValueError(("Incompatible result", label))
            scores = r["scores"]
            status = "新版實測"
        else:
            statepath = (RUN if primary else HERE) / "queue.json"
            jobs = (
                {r["id"]: r["status"] for r in read(statepath)["jobs"]}
                if statepath.exists()
                else {}
            )
            current = jobs.get(("m04-coco-" if primary else "ap-") + label)
            if current == "running":
                status = "評分中"
            elif current in ("failed", "blocked"):
                status = "評分中斷" if current == "failed" else "前項未完成"
            elif status == "待訓練" and jobs.get("train-" + label[4:]) == "running":
                status = "訓練中"
        size = entry["model_bytes"] if entry else None
        if (
            label.startswith("fit-")
            and (LAYERS / (label[4:] + ".json")).exists()
            and entry is None
        ):
            control = read(LAYERS / (label[4:] + ".json"))
            size = read(LAYERS / "dev" / (control["key"] + ".json"))["model_bytes"]
            status = "已訓練，待評分"
        values[label] = (label, size, scores, status)
    return values


GROUPS = [
    (
        "哪個版本兼顧大小和準確度",
        ["old-" + k for k in ("w8", "w6467", "w5447", "w4447", "previous")],
    ),
    (
        "4 位元用哪種量化方法",
        ["old-" + k for k in ("uniform4", "lsq4", "table4", "feature4")]
        + ["bit-combined"],
    ),
    (
        "多留 1 位元，放在哪一區",
        ["parent", *["bit-" + k for k in BITS if k not in ("base", "combined")]],
    ),
    ("3 位元下，訓練哪區最有效", [*FIRST, *["fit-" + k for k in NAMES]]),
]


def compare(values):
    """Paired image resamples, using the same seed, detector boxes and reducer."""
    ref = read(HERE / "reference71.json")
    draws = {}
    for key, (label, _, scores, _) in values.items():
        if not scores:
            continue
        if key.startswith("old-"):
            item = ref["rows"][label]
            root, name = original("m04"), item["key"]
            match = item["matches"]
        else:
            root = STUDY if label in FIRST else LAYERS / label.split("-")[0]
            name = label
            match = read(root / "formal" / label / "coco/scores.json")["matches"]
        cache = root / "paired_draws" / (name + ".json")
        if not cache.exists():
            continue
        x = read(cache)
        if (
            x["matches_sha256"] != match
            or x["membership"] != ref["membership"]
            or x["seed"] != 1220
            or len(x["draws"]) != 1000
            or abs(scores["AP"] - x["point"]) > 1e-8
        ):
            raise ValueError(("Different resampling protocol", key))
        draws[key] = x["draws"]
    intervals = {}
    for key, resamples in draws.items():
        for base in (
            "old-w8",
            "old-table4",
            "parent",
            "vector",
            "previous",
            "plain",
            "rolled",
        ):
            if base not in draws or key == base:
                continue
            sorted_delta = sorted(
                a - b for a, b in zip(resamples, draws[base], strict=True)
            )

            def quantile(p, values=sorted_delta):
                pos = p * (len(values) - 1)
                i = int(pos)
                return values[i] + (pos - i) * (values[i + 1] - values[i])

            intervals.setdefault(key, {})[base] = [quantile(0.025), quantile(0.975)]
    return intervals


def publish():
    values = rows()
    intervals = compare(values)
    base = values["old-w8"]
    total = base[1]
    ap = base[2]["AP"]
    count = sum(bool(v[2]) for k, v in values.items() if not k.startswith("old-"))
    lines = [
        "# M04 單模型姿態量化成績",
        "",
        "[第 06 組正式系統](system/index.html)使用 S16 偵測到的人框，基準為 70.941 AP。本頁只比較 M04。",
        "",
        f"**先看平衡版**。相較 8 位元，模型縮小 29.67%，AP 從 {ap:.3f} 到 {values['old-w6467'][2]['AP']:.3f}，差 −0.047 分。這是先前完成的結果。",
        "",
        f"新版已通過完整評分 **{count} / {len(FIRST) + len(NEW)} 組**。全表用 COCO val2017 的 5,000 張影像和同一批 104,125 個固定人框，AP 越高越好。初篩、訓練和影片結果不列入 AP 欄。",
        "",
        "表中四區的數字都是權重位元數。骨幹提取影像特徵，SS2D 讓資訊沿影像傳遞，Transformer 判斷關節和影像的關係，最後一區輸出座標與信心分數。縮小比例按含索引和查表的整數模型大小計算。",
        "",
        "[互動版](AP.html) · [主佇列](STATUS.md) · [分區實驗佇列](aligned/STATUS.md) · [完整指標與檔案大小](AP.csv) · [評分依據](aligned/reference71.json)",
    ]
    for title, items in GROUPS:
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| 版本或做法 | 骨幹 | SS2D | Transformer | 輸出 | AP | 比 8 位元 | 縮小 | 狀態 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for key in items:
            label, size, scores, status = values[key]
            title, width = description(label)
            bits = " | ".join(width.split("／"))
            value, change = (
                ("—", "—")
                if not scores
                else (f"{scores['AP']:.3f}", f"{scores['AP'] - ap:+.3f}")
            )
            saved = "—" if not size else f"{100 * (1 - size / total):.2f}%"
            lines.append(
                f"| {title} | {bits} | {value} | {change} | {saved} | {status} |"
            )
    lines.extend(
        [
            "",
            "先前訓練的 3 位元版本在新版重新測一次，用來檢查實作變動是否影響分數。同一個模型在多張表出現時只計一次。另有 S16 偵測模型使用球、球棒和人框指標，分開報告。",
            "",
        ]
    )
    atomic(RUN / "AP.md", "\n".join(lines))
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(
        [
            "編號",
            "方法",
            "骨幹",
            "SS2D",
            "Transformer",
            "輸出",
            "AP",
            "AP50",
            "AP75",
            "AR",
            "與 W8 差值",
            "95% 下限",
            "95% 上限",
            "模型 bytes",
            "狀態",
        ]
    )
    for key, (label, size, scores, status) in values.items():
        title, width = description(label)
        writer.writerow(
            [
                key,
                title,
                *width.split("／"),
                *[scores.get(k, "") for k in ("AP", "AP .5", "AP .75", "AR")],
                scores["AP"] - ap if scores else "",
                *intervals.get(key, {}).get("old-w8", ["", ""]),
                size,
                status,
            ]
        )
    atomic(RUN / "AP.csv", "\ufeff" + stream.getvalue())
    data = {
        "groups": GROUPS,
        "items": {
            k: [description(v[0])[0], description(v[0])[1].split("／"), *v[1:]]
            for k, v in values.items()
        },
        "intervals": intervals,
        "completed": count,
        "planned": len(FIRST) + len(NEW),
    }
    template = Path(__file__).with_name("ap_template.html").read_text()
    atomic(
        RUN / "AP.html",
        template.replace(
            "__EXPERIMENTS__",
            json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"),
        ),
    )


if __name__ == "__main__":
    publish()
