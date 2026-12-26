"""Index the score tables with their original units, protocol and source files."""

import csv
import io
import os
from tempfile import NamedTemporaryFile

from .protocol import ROOT, RUN, read
from .system_plan import HERE

DOC = ROOT / "docs"
M04_GROUPS = {
    "adaptive-formal": "自適應權重",
    "activation-formal": "矩陣輸入",
    "combined-scores": "權重與激活組合",
    "levels-scores": "量化階數",
    "mirror-scores": "碼表方向",
    "narrow-scores": "中間特徵",
    "routing-scores": "通道路由",
    "scale6-scores": "SS2D 倍率",
    "six-scores": "6 MB 選型",
    "switch-scores": "碼表切換",
    "twin-scores": "共用碼表",
    "two-bit-scores": "2 位元",
}
S16_NAMES = {
    "w8": "8 位元基準",
    "compact": "原精簡版",
    "parent": "T4 未校準輸出頭",
    "uniform": "均勻校準",
    "boundary": "門檻加權",
    "occupancy": "門檻與大小加權",
    "rolled": "位置錯開",
}
FIELDS = [
    "評分方式",
    "實驗",
    "設定",
    "權重位元",
    "模型 bytes",
    "姿態 AP",
    "姿態 AP50",
    "姿態 AP75",
    "姿態 F1",
    "球 AP",
    "球棒 AP",
    "MLB 球 F1",
    "人框 AP",
    "來源",
]
POSE = "M04 固定 104,125 人框"
BOX = "S16 球與球棒"
END = "06 整數串接"
DIAG = "06 固定 10,880 人框"
REF = "06 官方基準"


def rel(path):
    return os.path.relpath(path, HERE)


def save_text(path, text):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def write_csv(path, headers, rows):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(headers)
    w.writerows(rows)
    save_text(path, "\ufeff" + out.getvalue())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def entry(
    metric,
    group,
    key,
    source,
    *,
    bits="",
    size="",
    pose=None,
    ball="",
    bat="",
    f1="",
    person="",
):
    s = pose or {}
    return [
        metric,
        group,
        key,
        bits,
        size,
        s.get("AP", ""),
        s.get("AP50", ""),
        s.get("AP75", ""),
        s.get("F1", ""),
        ball,
        bat,
        f1,
        person,
        rel(source),
    ]


def history():
    for name, title in (
        ("RESULTS.json", "初始量化"),
        ("REGION_RESULTS.json", "四區量化"),
    ):
        source = ROOT / name
        v = read(source)
        for tag, q in v.items():
            if tag not in ("m04", "s16"):
                continue
            tests = q.get("formal") or {
                k: {t: q[t][k] for t in ("coco", "mlb", "bbat") if t in q and k in q[t]}
                for k in q["coco"]
            }
            for k, r in tests.items():
                key = k + (" · " + r["key"] if r.get("key") else "")
                if tag == "m04":
                    if r["coco"]["crops"] != 104125:
                        raise ValueError((name, k))
                    yield entry(
                        POSE,
                        title,
                        key,
                        source,
                        pose=r["coco"],
                        size=r.get("model_bytes", ""),
                    )
                else:
                    b = r["bbat"]
                    yield entry(
                        BOX,
                        title,
                        key,
                        source,
                        ball=b["ball"]["AP"],
                        bat=b["bat"]["AP"],
                        f1=r["mlb"]["ball"]["F1"],
                        person=r["coco"]["person_AP"],
                        size=r.get("model_bytes", ""),
                    )
    for name, title in M04_GROUPS.items():
        source = DOC / ("m04-" + name + ".csv")
        for r in rows(source):
            if not r.get("AP"):
                continue
            key = r.get("name") or r.get("profile") or r["key"]
            if key != r["key"]:
                key += " · " + r["key"]
            yield entry(
                POSE,
                title,
                key,
                source,
                bits=r.get("bits", ""),
                size=r.get("model_bytes", ""),
                pose=r,
            )
    source = RUN / "AP.csv"
    for r in rows(source):
        yield entry(
            POSE,
            "分區與訓練",
            r["方法"],
            source,
            bits="/".join(r[z] for z in ("骨幹", "SS2D", "Transformer", "輸出")),
            size=r["模型 bytes"],
            pose=r,
        )
    source = DOC / "s16-adaptive-formal.csv"
    for r in rows(source):
        yield entry(
            BOX,
            "原 80 類人框",
            r["key"],
            source,
            bits=r["bits"],
            size=r["model_bytes"],
            ball=r["ball_AP"],
            bat=r["bat_AP"],
            f1=r["mlb_F1"],
            person=r["person_AP"],
        )
    source = RUN / "s16/formal.json"
    models = read(RUN / "s16/reduction.json")["models"]
    labels = {m["key"]: name for name, m in models.items()}
    for k, r in read(source)["rows"].items():
        name = labels[k]
        if r["single_class_sha256"] != models[name]["sha256"]:
            raise ValueError("S16 payload mismatch")
        yield entry(
            BOX,
            "06 單類人框",
            S16_NAMES[name],
            source,
            bits="8/8/8/8" if name == "w8" else "6/4/6/6",
            size=models[name]["model_bytes"],
            ball=100 * r["bbat"]["ball_ap"]["AP50_95"],
            bat=100 * r["bbat"]["bat_ap"]["AP50_95"],
            f1=100 * r["mlb"]["ball"]["f1"],
        )


def inventory():
    folder = HERE / "sources.csv"
    files = []
    for f in sorted(DOC.glob("*.csv")) + [RUN / "AP.csv"]:
        with f.open(encoding="utf-8-sig", newline="") as inp:
            table = csv.reader(inp)
            columns = next(table)
            n = sum(1 for _ in table)
        files.append([f.name, n, len(columns), rel(f)])
    write_csv(folder, ["來源表", "紀錄數", "欄位數", "相對路徑"], files)
    return files
