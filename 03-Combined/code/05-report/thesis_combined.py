"""Join complete 06 evaluations and the frozen queue without treating pending scores as zero."""

from .ablation import SCORES, STUDY, M, Y
from .protocol import ROOT, RUN, read, sha
from .system_catalog import rows, write_csv
from .system_eval import BASE, HERE

ARCHIVE = RUN / "overview"
OUTPUT = STUDY / "all-system.csv"


def side_scores():
    person = {r["s16"]: float(r["AP"]) for r in rows(STUDY.parent / "person.csv")}
    ball = {
        r["S16 ID"]: [float(r[k]) for k in ("球 AP", "球棒 AP", "MLB 球 F1")]
        for r in rows(ARCHIVE / "csv/bbat-mlb.csv")
    }
    for y in ("balanced", *Y):
        path = STUDY / "baseball" / (y + ".json")
        if path.is_file():
            r = read(path)
            ball[y] = [
                100 * r["bbat"][k + "_ap"]["AP50_95"] for k in ("ball", "bat")
            ] + [100 * r["mlb"]["ball"]["f1"]]
        path = STUDY / "person" / y / (BASE + "-scores.json")
        if path.is_file():
            person[y] = read(path)["result"]["AP"]
    return person, ball


def combine():
    archive = read(ARCHIVE / "audit.json")
    person, ball = side_scores()
    yinfo, minfo = archive["y"], archive["m"]
    existing = archive["runs"]
    systems = {
        k: (v["y"], v["m"], v["group"])
        for k, v in existing.items()
        if v["y"] != "reference"
    }
    for y, m in SCORES:
        phase = "YOLO" if y in Y else ("M04" if m in M else "訓練增益轉移")
        systems[y + "-" + m] = (y, m, "本輪・" + phase)
    if len(systems) != 56:
        raise ValueError("Unexpected 06 system list")
    target = existing["reference"]["AP"]
    base_size = existing["w8-w8"]["bytes"]
    items = []
    for name, (y, m, stage) in systems.items():
        ref = name == "reference"
        p = HERE / "reference.json" if ref else HERE / "scores" / name / "proof.json"
        yi = yinfo.get(y, {"key": Y.get(y), "bits": "6/4/6/6" if y in Y else None})
        mi = minfo.get(m, {"key": M.get(m), "bits": "4/4/4/8" if m in M else None})
        s = {}
        size = None
        if p.exists():
            proof = read(p)
            s = proof["scores"]
            if s["images"] != 5000 or s["box_threshold"] != 0.25:
                raise ValueError(name)
            if name in existing and s["AP"] != existing[name]["AP"]:
                raise ValueError("Archived score changed: " + name)
            if not ref:
                det = read(HERE / "detections" / y / "proof.json")
                if (
                    proof["s16"] != y
                    or proof["m04"] != m
                    or proof["batch"] != 1
                    or proof["joint_group"] != 4
                    or det["batch"] != 1
                    or det["with_fp_opcode"]
                    or proof["with_fp_opcode"]
                    or det["source"] != proof["source"]
                    or det["threshold"] != 0.25
                    or proof["inputs"] != sha(HERE / "crops" / y / "proof.json")
                    or s["boxes"] != det["boxes"]
                ):
                    raise ValueError("Incompatible 06 proof: " + name)
                for k, record, model in [(y, det, yi), (m, proof, mi)]:
                    if "hash" in model:
                        expect = model["hash"]
                    else:
                        expect = read(STUDY / "models" / k / "model.json")["qms"]
                    if record["qms"] != expect:
                        raise ValueError("Mismatched model: " + k)
                size = proof["bytes"] + det["bytes"]
        elif name in existing:
            raise FileNotFoundError(p)
        status = "已有成績" if s else "尚無成績"
        if name == "ylut-mlut":
            status = "保留的查表壓縮對照"
        items.append(
            [
                name,
                stage,
                status,
                "reference" if ref else y,
                yi["bits"],
                yi["key"],
                "reference" if ref else m,
                mi["bits"],
                mi["key"],
                s.get("AP"),
                s["AP"] - target if s else None,
                s.get("F1"),
                s.get("wrists"),
                s.get("boxes"),
                person.get("reference" if ref else y),
                *ball.get(y, [None] * 3),
                size,
                size / 1e6 if size else None,
                100 * (1 - size / base_size) if size else None,
                str(p.relative_to(ROOT)) if s else None,
            ]
        )
    items.sort(key=lambda row: (row[0] != "reference", row[9] is None, -(row[9] or 0)))
    write_csv(
        OUTPUT,
        [
            "組合 ID",
            "階段",
            "狀態",
            "YOLO",
            "S16 位元",
            "S16 配置",
            "MambaPose",
            "M04 位元",
            "M04 配置",
            "Pose AP",
            "差原版",
            "姿態 F1",
            "手腕 PCK",
            "人框數",
            "人框 AP",
            "BBAT 球 AP",
            "BBAT 球棒 AP",
            "MLB 球 F1",
            "兩個 QMS bytes",
            "QMS MB",
            "較雙 W8 省下 %",
            "分數證據",
        ],
        items,
    )
    print(
        "Integrated integer scores",
        sum(r[9] is not None for r in items) - 1,
        "/ 55",
        flush=True,
    )


if __name__ == "__main__":
    combine()
