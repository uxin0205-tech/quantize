"""Join four archived S16 + M04 runs. No inference or training is needed."""

import csv
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATA = OUT.parent
WORK = DATA.parent / ".work"
sys.path.insert(0, str(DATA / "yolo_coco/code"))
from study import CONTROL, FULL, RUN, SYSTEM, read, sha
from workbook import write_book

sys.path.insert(0, str(RUN / "m04/joint4"))
from stream_decode import recover

HEADERS = ["Setting", "Pose AP", "Ball AP", "Bat AP", "Weight (MB)"]
LABELS = [
    "FP32",
    "All INT8",
    "Mixed-bit YOLO + INT8 MambaPose",
    "Mixed-bit YOLO + mixed-bit MambaPose",
]


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def package(path, digest, source, payload):
    # A QMS includes metadata and tables. Separately count the decoded weights.
    assert sha(path) == digest, path
    files = recover(path.read_bytes())
    index = json.loads(files["index.json"])
    assert index["release_or_addon_sha256"] == source
    assert index["payload_sha256"] == payload
    return path.stat().st_size, len(files["weights.bin"])


def collect():
    coco = DATA / "yolo_coco"
    audit = read(coco / "audit.json")
    detectors = {r["key"]: r for r in records(coco / "summary.csv")}
    sports = {(r["key"], r["metric"]): r for r in records(coco / "sports_check.csv")}
    system = RUN / "system"
    native = read(system / "reference.json")
    dual = read(system / "scores/w8-w8/proof.json")
    w8_det = read(system / "detections/w8/proof.json")
    base = read(DATA / "mamba_backbone/provenance.json")
    final = read(DATA / "mamba_readout/provenance.json")
    selected = read(DATA / "mamba_readout/selected.json")
    assert base["no_flip"] and final["no_flip"] and not audit["protocol"]["flip"]
    assert base["crops"] == final["crops"] and base["detector"] == final["detector"]
    assert native["source"] == dual["source"] == base["crops"]["source"]
    assert selected["detector"] == base["detector"]["profile"] == "c6ptq"
    w8, mixed = base["w8"], final["results"]["n7"]
    assert w8["model"]["key"] == FULL
    assert selected["policy"] == mixed["model"]["policy"]
    assert mixed["model"]["key"] == "n5_n6_h5_n7"
    archived = {r["id"]: r for r in records(DATA.parent / "03-Combined/data/AP.csv")}
    for name, run in [("reference", native), ("w8-w8", dual)]:
        assert float(archived[name]["Pose_AP"]) == run["scores"]["AP"]
    (chosen,) = (
        r
        for r in records(DATA / "mamba_readout/results.csv")
        if r["run"] == mixed["model"]["key"]
    )
    assert float(chosen["AP"]) == mixed["AP"]
    assert chosen["payload_sha256"] == mixed["model"]["payload_sha256"]
    (ptq,) = (
        r
        for r in records(DATA / "mamba_qat/results.csv")
        if r["detector"] == "c6ptq" and r["pose"] == "ptq"
    )
    assert float(ptq["AP"]) == mixed["AP"]
    assert ptq["pose_payload"] == mixed["model"]["payload_sha256"]
    assert ptq["detector_sha256"] == base["detector"]["sha256"]
    assert w8_det["qms"] == detectors[FULL]["file_sha256"]
    assert ptq["detector_sha256"] == detectors[CONTROL]["file_sha256"]

    # M04's .pt is an add-on. Count all parameters in the assembled FP32 models.
    s16 = read(SYSTEM / "yolo_part/p5_s16/results/release.json")
    m04 = read(SYSTEM / "optimized/frame/results/m04_4.json")
    assert s16["sha256"] == detectors["fp32"]["file_sha256"]
    assert m04["candidate"] == native["raw"]
    assert s16["cost"]["params"] == audit["fp32"]["source_parameters"]
    ybytes = {"fp32": (4 * s16["cost"]["params"],) * 2}
    pbytes = {"fp32": (4 * m04["params"],) * 2}
    for key, path in (
        (FULL, RUN / "s16/runtime/models/w8.qms"),
        (CONTROL, DATA / "mamba_readout" / selected["detector_weights"]),
    ):
        model = audit["protocol"]["models"][key]
        ybytes[key] = package(
            path, detectors[key]["file_sha256"], s16["sha256"], model["trimmed_sha256"]
        )
        assert ybytes[key][0] == int(detectors[key]["file_bytes"])
    pbytes["w8"] = package(
        RUN / "m04/joint4/models/w8.qms",
        dual["qms"],
        m04["source"],
        w8["model"]["payload_sha256"],
    )
    pbytes["ptq"] = package(
        DATA / "mamba_qat/models/runtime/models/ptq.qms",
        ptq["pose_qms_sha256"],
        m04["source"],
        ptq["pose_payload"],
    )
    assert pbytes["ptq"][0] + ybytes[CONTROL][0] == int(ptq["pair_qms_bytes"])

    runs = [
        ("fp32", "fp32", native["scores"], m04["boxes"], system / "scores/reference"),
        (FULL, "w8", dual["scores"], w8_det["boxes_sha256"], system / "scores/w8-w8"),
        (CONTROL, "w8", w8, base["crops"]["boxes"], WORK / "mamba_backbone/scores/w8"),
        (
            CONTROL,
            "ptq",
            mixed,
            final["crops"]["boxes"],
            WORK / "mamba_readout/c6ptq_n5_n6_h5/scores/n7",
        ),
    ]
    rows, weights, sources = [], [], []
    for label, (y, p, result, boxes, folder) in zip(LABELS, runs, strict=True):
        receipt = folder / "s16-m04-scores.json"
        pose = read(receipt)["result"]
        digest = sha(receipt)
        if "receipt_sha256" in result:
            assert result["receipt_sha256"] == digest
        assert pose["images"] == 5000 and pose["box_threshold"] == 0.25
        assert pose["AP"] == result["AP"]
        det, measurement = detectors[y], audit["measurements"][y]
        check = measurement["person"]["person_check"]
        assert check["boxes_sha256"] == boxes and check["person_boxes"] == pose["boxes"]
        assert y == "fp32" or check["identical"]
        bbat = measurement["ball_bat"]
        assert bbat["inputs_sha256"] == audit["protocol"]["ball_bat"]["inputs_sha256"]
        assert bbat["output_sha256"] == det["ball_bat_predictions_sha256"]
        assert bbat["images"] == 600 and not bbat["flip"]
        assert (
            det["ball_bat_dataset"] == "BBAT search-val" and float(det["ball_bat_floor"]) == 0.001
        )
        ball, bat = float(det["ball_AP"]), float(det["bat_AP"])
        for metric, value in (("ball", ball), ("bat", bat)):
            assert float(sports[y, metric]["AP"]) == value
        ysize, yraw = ybytes[y]
        psize, praw = pbytes[p]
        total = (ysize + psize) / 1e6
        rows.append([label, pose["AP"], ball, bat, total])
        weights.append([label, ysize, psize, ysize + psize, yraw, praw, yraw + praw])
        sources.append(
            [
                label,
                y,
                p,
                pose["boxes"],
                str(receipt.relative_to(WORK.parent)),
                digest,
                det["file_sha256"],
                bbat["output_sha256"],
            ]
        )
    return rows, weights, sources


def save_csv(name, columns, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def publish(rows, weights, sources):
    weight_cols = [
        "Setting",
        "YOLO (B)",
        "MambaPose (B)",
        "Total (B)",
        "YOLO raw (B)",
        "MambaPose raw (B)",
        "Total raw (B)",
    ]
    source_cols = [
        "Setting",
        "YOLO key",
        "MambaPose profile",
        "Person boxes",
        "COCO pose receipt",
        "Receipt SHA256",
        "YOLO SHA256",
        "BBAT predictions SHA256",
    ]
    save_csv("comparison.csv", HEADERS, rows)
    save_csv("weights.csv", weight_cols, weights)
    save_csv("sources.csv", source_cols, sources)
    delta = [
        [
            row[0],
            *[v - ref for v, ref in zip(row[1:], rows[0][1:])],
            100 * (1 - row[-1] / rows[0][-1]),
        ]
        for row in rows
    ]
    write_book(
        OUT / "comparison.xlsx",
        {
            "量化前後": (
                "Pose AP 用 COCO val2017 的 5,000 張原圖，Ball 與 Bat AP 用 BBAT search-val 的 600 張原圖。INT8 指四區 W8。",
                HEADERS,
                rows,
            ),
            "與 FP32 比較": (
                "各設定減去 FP32。AP 差以點為單位，權重減少率按兩模型的合計大小計算。",
                [
                    "Setting",
                    "Pose AP 差",
                    "Ball AP 差",
                    "Bat AP 差",
                    "Weight 差 (MB)",
                    "減少率 (%)",
                ],
                delta,
            ),
            "權重明細": (
                "FP32 依參數數量乘 4 bytes 估算。量化後前三個數值為 QMS 檔案大小，raw 為解碼後的 weights.bin 大小。1 MB = 1,000,000 B。",
                weight_cols,
                weights,
            ),
            "設定與來源": (
                "混合位元配置中，YOLO 為 C6 / H5 / C7 / H6，MambaPose 為 N5 / N6 / H5 / N7。完整雜湊見 sources.csv。",
                source_cols[:5],
                [r[:5] for r in sources],
            ),
        },
        heading="YOLO + MambaPose",
    )


def draw(rows):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    mpl.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "m04"})
    fig = plt.figure(figsize=(13.4, 6.0), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1340), ylim=(600, 0))
    ax.set_axis_off()
    dark, muted, green = "#142E47", "#475F73", "#006853"

    def label(x, y, s, size, color=dark, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=align,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    label(38, 43, "YOLO + MambaPose quantization", 24, bold=True)
    label(
        40,
        86,
        "Pose AP on COCO val2017 (5,000 images)    ·    Ball and Bat AP on BBAT search-val (600 images)    ·    No flip",
        13,
        muted,
    )
    ax.add_patch(Rectangle((36, 119), 1268, 58, facecolor=dark))
    columns = [58, 614, 804, 994, 1194]
    for i, name in enumerate(HEADERS):
        label(columns[i], 148, name, 14, "white", True, "left" if not i else "center")
    settings = [
        "YOLO FP32   /   MambaPose FP32",
        "YOLO W8   /   MambaPose W8",
        "YOLO C6 H5 C7 H6   /   MambaPose W8",
        "YOLO C6 H5 C7 H6   /   MambaPose N5 N6 H5 N7",
    ]
    for j, (row, detail) in enumerate(zip(rows, settings, strict=True)):
        y = 177 + j * 84
        selected = j == 3
        color = green if selected else dark
        bg = ("#FFFFFF", "#F2F6FA", "#FFFFFF", "#E3F5F0")[j]
        ax.add_patch(Rectangle((36, y), 1268, 84, facecolor=bg))
        if selected:
            ax.add_patch(Rectangle((36, y), 5, 84, facecolor=green))
        label(58, y + 28, row[0], 14, color, True)
        label(58, y + 57, detail, 11.5, muted)
        for i, v in enumerate(row[1:], 1):
            label(
                columns[i],
                y + 42,
                f"{v:.3f}" if i == 4 else f"{v:.4f}",
                17,
                color,
                selected,
                "center",
            )
    label(
        40,
        544,
        "Weight includes both models in decimal MB. FP32 uses 4 bytes per parameter. Quantized sizes use the two QMS files.",
        11.5,
        muted,
    )
    label(
        40,
        573,
        "INT8 refers to W8 weights. Pose AP uses OKS 0.50–0.95. Ball and Bat AP use box IoU 0.50–0.95.",
        11.5,
        muted,
    )
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"comparison.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to validate the evaluation records.")
    results, sizes, receipts = collect()
    publish(results, sizes, receipts)
    draw(results)
