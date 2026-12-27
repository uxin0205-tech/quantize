"""Describe COCO rows by their actual detector and pose receipt, including seed aliases."""

from collections import defaultdict

from final06 import coordinate_plan as coord
from final06 import site_plan as site
from final06.protocol import read, sha
from final06.system_eval import HERE

from . import plan as y
from . import pose_plan as m
from .figures import M_NAMES, Y_NAMES
from .materials import M_TAG, Y_TAG

YOLO = {
    **Y_TAG,
    "reference": "原版人框",
    "yequal": "人框投影等權",
    "yroll": "人框投影錯位",
    "ygate": "裁切加權",
    "research": "研究版",
    "yl4": "融合區 L4",
    "yn4": "融合區 N4",
    "yh4": "融合區 H4",
    "yj4": "融合區 J4",
    "yfour": "全區 T4",
    "ylut": "查表對照",
    "r27b": "重校正平衡版",
    "r27c": "重校正精簡版",
}
POSE = {
    **M_TAG,
    "reference": "原版姿態",
    "mroll": "W4 錯位",
    "mspatial": "W4 空間加權",
    "mchoice": "T4 / F4 / T4",
    "mlut": "查表對照",
    "bit-combined": "T4 / M4 / T4",
    "mb4": "三區 B4",
    "mh4": "三區 H4",
    "mn4": "三區 N4",
    "mj4": "三區 J4",
    "parent": "W3 起點",
    "w5447": "5/4/4/7",
    "w4447": "4/4/4/7",
    "rolled": "W3 早期錯位",
    "fit-pair": "分組擬合",
    "qa_x": "早期座標對照",
    "previous": "早期訓練",
}
ROI = {"e": "等權", "s": "加權移位", "c": "裁切加權"}


def descriptions():
    dets = {k: (k, v, None) for k, v in YOLO.items() if k not in y.ARMS}
    poses = {k: (k, v, None) for k, v in POSE.items() if k not in m.ARMS}
    for s in y.SEEDS:
        for a, v in Y_NAMES.items():
            dets[y.name(a, s)] = ("fusion-" + a, "融合區" + v, s)
        for a, v in M_NAMES.items():
            poses[m.name(a, s)] = ("grid-" + a, "W4 " + v, s)
        for a, v in site.ARMS.items():
            poses[site.label(s, a)] = ("site-" + a, "W3 " + v, s)
        for a, v in coord.ARMS.items():
            poses[coord.label(s, a)] = ("coord-" + a, "W3 " + v, s)
        for code, method in ROI.items():
            dets[f"roi{s}{code}"] = ("roi-" + code, "投影層" + method, s)
    return dets, poses


def describe(entries, models=None):
    dets, poses = descriptions()
    pairs = {}
    rows = []
    for entry in entries:
        tag = entry["id"]
        p = (
            HERE / "reference.json"
            if tag == "reference"
            else HERE / "scores" / tag / "proof.json"
        )
        receipt = read(p)
        scores = receipt["scores"]
        det = receipt.get("s16", "reference")
        pose = receipt.get("m04", "reference")
        if sha(p) != entry["proof"] or (tag != "reference" and tag != f"{det}-{pose}"):
            raise ValueError(("Incorrect row linkage", tag))
        yc, yn, ys = dets[det]
        mc, mn, ms = poses[pose]
        if ys and ms and ys != ms:
            raise ValueError(("Unmatched seed", tag))
        if det == "reference":
            kind = "原始系統" if pose == "reference" else "固定原版人框"
        else:
            kind = "整數串接"
        r = {
            "id": tag,
            "type": kind,
            "family": yc + " / " + mc,
            "det": det,
            "pose": pose,
            "yolo": yn,
            "mamba": mn,
            "seed": ys or ms,
            "images": scores["images"],
            "boxes": scores["boxes"],
            **{
                k: scores[k]
                for k in ("AP", "AP50", "AP75", "AP_M", "AP_L", "AR", "F1", "wrists")
            },
        }
        if int(entry["boxes"]) != r["boxes"] or r["AP"] != float(entry["Pose_AP"]):
            raise ValueError(("Unexpected score", tag))
        if pose != "reference":
            archives = [("m04", receipt)]
            if det != "reference":
                dp = read(HERE / "detections" / det / "proof.json")
                if dp["profile"] != det or dp["source"] != receipt["source"]:
                    raise ValueError(("Detector mismatch", tag))
                archives.append(("s16", dp))
            for k, proof in archives:
                qms = proof["qms"]
                r[k + "_bytes"] = proof["bytes"]
                r[k + "_sha256"] = qms
                if models is not None:
                    detail = models[qms]
                    r[k + "_bits"] = detail["policy"]
                    if (
                        detail["model"] != k
                        or int(detail["bytes"]) != proof["bytes"]
                        or int(detail["max_storage_bits"]) > 16
                        or detail["allow_float_escape"] != "False"
                    ):
                        raise ValueError(("Model storage exception", tag))
            if len(archives) == 2:
                r["bytes"] = r["m04_bytes"] + r["s16_bytes"]
                key = r["s16_sha256"], r["m04_sha256"]
                r["first_identical_qms_pair"] = pairs.setdefault(key, tag)
        rows.append(r)
    return rows


def families(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["family"]].append(i)
    for k, indices in groups.items():
        seeds = {rows[i]["seed"] for i in indices}
        if not (
            len(indices) == 1
            and seeds == {None}
            or len(indices) == 3
            and seeds == set(y.SEEDS)
        ):
            raise ValueError(("Incomplete seed family", k, indices, seeds))
    return groups
