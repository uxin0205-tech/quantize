"""Single table reader for the Excel, Matplotlib, and local HTML reports."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT.parents[1] / ".work/mamba_qat/preview"
Y_LABEL = {"PTQ": "C6 PTQ", "Original": "C6 QAT", "Reduced": "C6 QAT × 1/20"}
Y_SHORT = {"PTQ": "PTQ", "Original": "QAT", "Reduced": "QAT × 1/20"}
SCOPE = {
    "b": "Backbone",
    "s": "SS2D",
    "t": "Transformer",
    "r": "Readout",
    "bst": "First three",
    "bstr": "All four",
}
METHOD = {"f": "Fixed Code", "w": "Weight Only", "j": "Joint"}
METRIC = {"AP": "Pose AP", "AP50": "Pose AP50", "AP75": "Pose AP75"}
ORDER = ["ptq", *(s + a for s in SCOPE for a in METHOD)]
WIDTHS = "N5 / N6 / H5 / N7"


def number(s):
    if s == "":
        return ""
    try:
        return int(s)
    except ValueError:
        try:
            val = float(s)
            assert math.isfinite(val)
            return val
        except ValueError:
            return s


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def delta(value):
    return f"{value:+.4f}" if abs(value) >= 0.00005 else "0.0000"


def band(r, field="delta"):
    return f"[{delta(r[field + '_low'])}, {delta(r[field + '_high'])}]"


def setting(row, *, en=False):
    if row["group"] == "ptq":
        return "PTQ"
    if row["scope"] in ("First three", "All four") and not en:
        return (
            {"First three": "前三區", "All four": "四區"}[row["scope"]]
            + " "
            + row["method"]
        )
    return row["scope"] + " " + row["method"]


class View:
    def __init__(self, preview=False):
        self.out = PREVIEW if preview else ROOT
        self.info = read(self.out / "summary.csv")
        self.raw = read(self.out / "results.csv")
        self.sports = read(self.out / "sports.csv")
        self.box = read(self.out / "audit/detectors.csv")
        self.models = read(self.out / "audit/models.csv")
        self.by = {(r["yolo"], r["group"]): r for r in self.info}
        self.pairs = {(r["detector"], r["pose"]): r for r in self.raw}
        self.slices = {(r["subset"], r["yolo"], r["group"]): r for r in self.sports}
        self.ref = self.by["PTQ", "ptq"]
        self.groups = [g for g in ORDER if ("PTQ", g) in self.by]
        self.scopes = [s for s in SCOPE if s + "f" in self.groups]
        self.pose = [self.by["PTQ", g] for g in self.groups]
        self.yolo = [self.by[k, "ptq"] for k in Y_LABEL]
        self.matrix = [self.by[y, g] for g in self.groups for y in Y_LABEL]
        self.best = max(self.info, key=lambda r: r["AP"])
        self.qat = (
            max(self.pose[1:], key=lambda r: r["AP"]) if len(self.pose) > 1 else None
        )
        self.dual = max(
            (r for r in self.info if r["group"] != "ptq" and r["yolo"] != "PTQ"),
            key=lambda r: r["AP"],
            default=None,
        )
        self.single = max(self.raw, key=lambda r: r["AP"])
        self.example = max(
            (r for r in self.raw if r["pose"] != "ptq" and r["yolo"] == "PTQ"),
            key=lambda r: r["AP"],
            default=None,
        )
        assert self.ref["AP"] == self.pairs["c6ptq", "ptq"]["AP"]
        assert len(self.groups) == len(self.scopes) * 3 + 1
        assert (
            len(self.matrix) == len(self.info) == len(self.by) == len(self.groups) * 3
        )
        assert len(self.sports) == len(self.slices) == 2 * len(self.info)
        assert (
            len(self.raw)
            == len(self.pairs)
            == 7 * len(self.models)
            == sum(r["n"] for r in self.info)
        )
        if not preview:
            assert (
                len(self.groups) == 19
                and len(self.raw) == 385
                and len(self.models) == 55
            )

    def compare(self):
        return [
            {
                "scope": r["scope"],
                "method": r["method"],
                "group": r["group"],
                **{y: self.by[y, r["group"]]["AP"] for y in Y_LABEL},
                **{"delta_" + y: self.by[y, r["group"]]["delta"] for y in Y_LABEL},
            }
            for r in self.pose
        ]
