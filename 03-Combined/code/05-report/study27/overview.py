"""Derive all summaries from the signed-off workbook, paired results and table archive."""

import csv
import io
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from final06.protocol import COMMIT

from .archive import TARGET, inventory
from .charts import PRINCIPAL
from .explore import render
from .figures import M_NAMES, Y_NAMES
from .share import SHARE, C, M, Y

PDF = SHARE / C / "summary.pdf"
WEB = SHARE / "index.html"

LABELS = {
    "yolo": "YOLO",
    "mamba": "MambaPose",
    "external": "OCHuman",
    "combined.lsq4": "串接，等距",
    "combined.deployment": "串接，部署",
}


def archive_name(area, name):
    return f"{area}/1227/{name}"


def signed(value):
    v = float(value)
    return f"{v:+.3f}".replace("-", "−") if abs(v) >= 0.0005 else "0.000"


def interval(r):
    return f"[{signed(r['low'])}, {signed(r['high'])}]"


def verdict(r):
    if float(r["low"]) > 0:
        return "支持上升"
    if float(r["high"]) < 0:
        return "支持下降"
    return "涵蓋零"


def judgment(r):
    return f"{signed(r['mean'])} 點，{float(r['coverage_pct']):g}% 區間 {interval(r)}"


def status_message(r):
    if float(r["low"]) > 0:
        return "區間全在零以上"
    if float(r["high"]) < 0:
        return "區間全在零以下"
    return "區間涵蓋零，方向仍不確定"


def decimal(v):
    return f"{float(v):.3f}"


class Study:
    """No live models or GPU environment are needed to render this evidence."""

    def __init__(self, archive=TARGET, preview=None):
        self.archive = Path(archive)
        self.preview = preview is not None
        with ZipFile(self.archive) as f:
            names = inventory(f)
            self.files = {n: f.read(n) for n in names}
        if self.preview:
            self.local_snapshot(Path(preview))
        self.plan = self.doc(C, "plan")
        self.status = self.doc(C, "status")
        self.stamp = datetime.fromisoformat(self.status["updated"])
        self.comp = self.doc(C, "comparison")
        self.runs = {r["id"]: r for r in self.rows(C, "systems")}
        self.families = {r["family"]: r for r in self.rows(C, "families")}
        self.fits = self.rows(Y, "fusion-fit")
        self.int_trials = [r for r in self.runs.values() if r["bytes"]]
        self.assignments = [r for r in self.families.values() if r["bytes"]]
        self.original = float(self.runs["reference"]["AP"])
        self.new = {}
        self.contrasts = {}
        if not self.preview:
            self.checks = json.loads(self.read(f"{C}/checks/validation.json"))
            new = self.checks
            if (
                self.plan["system"] != COMMIT
                or not self.status["complete"]
                or self.status["total"] != 215
                or new["unique_pose_evaluations"] != len(self.runs)
                or len(self.runs) != 181
                or self.comp["families"] != len(self.families)
                or len(self.int_trials) != 178
                or len(self.assignments) != 96
                or round(self.original, 3) != 70.941
            ):
                raise ValueError("Incomplete report")
            self.contrasts = {
                (v["family"], v["comparison"]): v for v in self.rows(C, "contrasts")
            }
            for family, names in PRINCIPAL.items():
                for contrast, description in names.items():
                    key = (family, contrast)
                    item = self.contrasts[key]
                    if item["primary"] != "True" or item["metric"] != "Pose AP":
                        raise ValueError(key)
                    self.new[key] = {
                        **item,
                        "label": description,
                        "section": LABELS[family],
                    }
            if len(self.new) != 12:
                raise ValueError("Missing planned tests")
        self.dual = int(self.runs["w8-w8"]["bytes"])
        self.recommend = self.runs["balanced-w6467"]
        self.smallest = min(self.assignments, key=lambda r: float(r["bytes"]))
        self.top = max(self.assignments, key=lambda r: float(r["AP"]))
        self.top_single = max(self.int_trials, key=lambda r: float(r["AP"]))
        self.supported = Counter(verdict(r) for r in self.new.values())

    def local_snapshot(self, path):
        """Preflight layout with prior, real results only. Never publish a preview."""
        for area in (C, Y, M):
            where = SHARE / area
            for f in (where / "figures").glob("*.svg"):
                self.files[f"{area}/{f.name}"] = f.read_bytes()
            for f in (where / "data").rglob("*"):
                if f.suffix in (".csv", ".json"):
                    self.files[archive_name(area, f.name)] = f.read_bytes()
        for f in ("comparison.json", "systems.csv", "families.csv"):
            self.files[archive_name(C, f)] = (path / f).read_bytes()
        self.files.update(
            {
                f"{C}/frontier.svg": (path / "frontier.svg").read_bytes(),
                f"{C}/audit/pairwise.csv": (path / "pairwise.csv").read_bytes(),
                "study.xlsx": (path / "study.xlsx").read_bytes(),
            }
        )

    def read(self, key):
        return self.files[key]

    def has(self, key):
        return key in self.files

    def threshold_message(self):
        rows = self.rows(Y, "thresholds")
        lines = []
        for t in (0.75, 0.95):
            subset = [
                r for r in rows if r["baseline"] == "ynlsq4" and float(r["oks"]) == t
            ]
            if len(subset) != 15:
                raise ValueError("Missing threshold comparisons")
            a, b, c = [
                sum(int(r[k]) for r in subset) / 15
                for k in ("net_new", "net_common", "net_hits")
            ]
            lines.append(
                f"OKS {t:.2f} 時，配對變化 {a:+.1f} 人、共同配對 {b:+.1f} 人，合計 {c:+.1f} 人"
            )
        return (
            "相對 LSQ4，平均 15 組訓練的結果。"
            + "。".join(lines)
            + "。各項分開四捨五入。"
        ).replace("-", "−")

    def shift_table(self, fixed=False):
        descriptions = {
            "global": "直接共用",
            "shift": "只右移",
            "global_xy": "只翻轉",
            "shift_xy": "右移及翻轉",
        }
        rows = self.rows(C, "matched" if fixed else "shift-rtl")
        if len(rows) != 12:
            raise ValueError("Missing right-shift implementation")
        for r in rows:
            yield [
                r["ports"],
                descriptions[r["mode" if fixed else "design"]],
                f"{float(r['bram_equiv']):.1f}",
                r["lut"],
                r["ff"],
                f"{float(r['setup_ns']):+.3f}",
                f"{float(r['hold_ns']):+.3f}",
                "通過" if r["met"] == "True" else "未達標",
            ]

    def shift_tradeoff(self, fixed=False):
        source = self.rows(C, "matched" if fixed else "shift-rtl")
        a = {(int(r["ports"]), r["mode" if fixed else "design"]): r for r in source}
        result = []
        differences = []
        for n in (1, 2, 4):
            x, y = a[n, "global_xy"], a[n, "shift_xy"]
            db = float(y["bram_equiv"]) - float(x["bram_equiv"])
            dl = int(y["lut"]) - int(x["lut"])
            result.append(f"{n} 埠 {db:+.1f} BRAM、{dl:+d} LUT")
            differences.append(dl)
        if fixed:
            if any(
                {float(a[n, m]["bram_equiv"]) for m in ("global", "shift", "global_xy")}
                != {14.0 if n < 4 else 28.0}
                or float(a[n, "shift_xy"]["bram_equiv"]) != (12.0 if n < 4 else 24.0)
                for n in (1, 2, 4)
            ):
                raise ValueError("Different fixed memory outcomes")
            return (
                "固定配置下，單獨加入右移或翻轉都沒有減少 BRAM。兩者合用時，單埠和雙埠由 14 塊降至 12 塊，四埠由 28 塊降至 24 塊。相對只翻轉，邏輯 LUT 的變化依序為 "
                + "、".join(f"{v:+d}" for v in differences)
                + " 個。"
            )
        return (
            "由工具自行配置時，在翻轉版加入右移的用量變化為"
            + "，".join(result)
            + "。時序依各列的建立及保持餘裕判定。"
        ).replace("-", "−")

    def placement(self):
        rows = self.rows(C, "matched")
        r = next(x for x in rows if x["ports"] == "1" and x["mode"] == "global")
        if r["control_directory"] != "LUT":
            raise ValueError("Different inferred directory")
        met = sum(x["met"] == "True" for x in rows)
        return (
            "以單埠直接共用為例，將基準與索引從邏輯 LUT 移到 BRAM，"
            f"BRAM 從 {float(r['control_bram_equiv']):.1f} 變為 {float(r['bram_equiv']):.1f} 塊，"
            f"邏輯 LUT 從 {int(r['control_lut']):,} 變為 {int(r['lut']):,} 個，檔案大小不變。"
            f"12 組固定配置都通過全表功能比對，{met} 組達到 4 ns 目標。"
        )

    def rows(self, area, name):
        return list(
            csv.DictReader(
                io.StringIO(
                    self.read(archive_name(area, name + ".csv")).decode("utf-8-sig")
                )
            )
        )

    def doc(self, area, name):
        return json.loads(self.read(archive_name(area, name + ".json")))

    def explore(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            for name in (
                "systems.csv",
                "families.csv",
                "comparison.json",
                "pairwise.csv",
                "maximum.csv",
            ):
                key = (
                    f"{C}/audit/{name}"
                    if name.startswith(("pairwise", "maximum"))
                    else archive_name(C, name)
                )
                if self.preview and not self.has(key):
                    continue
                (parent / name).write_bytes(self.read(key))
            return render(parent, parent)

    def figure(self, area, stem):
        return self.read(f"{area}/{stem}.svg")

    def by_method(self, area, arm, field="AP"):
        key = "fusion-results" if area == Y else "grid-results"
        values = [
            float(r[field])
            for r in self.rows(area, key)
            if r["arm"] == arm and r[field]
        ]
        if not self.preview and len(values) != (
            3 if arm in (Y_NAMES if area == Y else M_NAMES) else 1
        ):
            raise ValueError((key, arm, field))
        return mean(values)

    def examples(self):
        for k, title in [
            ("reference / reference", "原始系統"),
            ("w8 / w8", "雙 W8"),
            ("balanced / w6467", "平衡版"),
            ("compact / w6467", "精簡版"),
            ("fusion-joint / w6467", "融合區聯合訓練"),
            ("fusion-person / w6467", "融合區人物加權"),
            ("fusion-joint / grid-db", "兩邊同時替換"),
            ("yfour / mchoice", "小容量對照"),
        ]:
            if self.preview and k not in self.families:
                continue
            r = self.families[k]
            yield [
                title,
                r["s16_bits"] or "—",
                r["m04_bits"] or "—",
                r["trials"],
                decimal(r["AP"]),
                signed(float(r["AP"]) - self.original),
                decimal(float(r["bytes"]) / 1e6) if r["bytes"] else "—",
                f"{float(r['saved_vs_dual_pct']):.2f}%" if r["bytes"] else "—",
            ]

    def yolo_message(self):
        a = self.by_method(Y, "joint")
        start = self.by_method(Y, "ynlsq4")
        w = self.contrasts["yolo", "joint-scale"]
        v = self.contrasts["yolo", "person-roll"]
        return (
            f"權重與步階聯合訓練的串接 Pose AP 為 {a:.3f}，比原 LSQ4 的 {start:.3f} 改變 {signed(a - start)} 點。"
            f"和只學步階相比，差 {judgment(w)}，{status_message(w)}。"
            f"人物加權相對移位對照差 {judgment(v)}，{status_message(v)}。"
        )

    def mamba_message(self):
        fixed = self.by_method(M, "df")
        free = self.contrasts["mamba", "dm-df"]
        avg = self.contrasts["mamba", "db-dm"]
        roll = self.contrasts["mamba", "db-dr"]
        return (
            f"非等距碼表固定整數碼、只調倍率，三次平均 Pose AP 為 {fixed:.3f}。"
            f"讓權重按矩陣平均格寬移動並調倍率，相對鎖碼差 {judgment(free)}。"
            f"兩區局部格寬比平均格寬多 {float(avg['mean']):.3f} 點，比移位對照多 {float(roll['mean']):.3f} 點，這兩個 99% 區間都涵蓋零。"
        )

    def combined_message(self):
        a = self.new["combined.lsq4", "both"]
        b = self.new["combined.deployment", "both"]
        return (
            f"在相同的等距起點下，兩邊各自完成聯合訓練後一起替換，差 {judgment(a)}，{status_message(a)}。"
            f"相對精簡版，換成新融合區和兩區局部格寬，差 {judgment(b)}，{status_message(b)}。"
        )

    def external_message(self):
        e = self.new["external", "compact"]
        return (
            f"固定精簡版 YOLO，在 OCHuman 的人體尺度監督減向量監督為 {judgment(e)}，{status_message(e)}。"
            f"排除與驗證集重疊的影像 1194 後，平均差為 {signed(e['without_image_1194'])} 點。"
        )

    def calibration_rows(self):
        scores = {v["det"]: v for v in self.rows(Y, "calibration-results")}
        for v in self.rows(Y, "calibration-differences"):
            name = {"compact": "精簡版", "balanced": "平衡版"}[v["before"]]
            field = "AP" if v["metric"] == "pose" else "person_AP"
            title = "Pose AP" if v["metric"] == "pose" else "人框 AP"
            yield [
                name,
                title,
                decimal(scores[v["before"]][field]),
                decimal(scores[v["after"]][field]),
                signed(v["difference"]),
                f"[{signed(v['lo9875'])}, {signed(v['hi9875'])}]",
            ]

    def primary_table(self):
        for r in self.new.values():
            yield [
                r["section"],
                r["label"],
                signed(r["mean"]),
                f"{float(r['coverage_pct']):g}%",
                interval(r),
                verdict(r),
            ]

    def stage_counts(self):
        for group in self.plan["stages"]:
            rows = [r for r in self.rows(C, "jobs") if r["phase"] == group["id"]]
            if len(rows) != group["steps"]:
                raise ValueError("No work receipts")
            done = sum(r["status"] == "done" for r in rows)
            yield [group["title"], done, len(rows)]

    def summary_line(self):
        if self.preview:
            return "排版預覽，使用第一階段實測。後續結果尚未完整。"
        f = self.supported
        return (
            f"12 項主要比較中，{f['支持上升']} 項區間全為正、{f['支持下降']} 項全為負，"
            f"{f['涵蓋零']} 項涵蓋零。各研究問題分開校正。涵蓋零不足以證明兩種方法等效。"
        )

    def ranking(self):
        r = self.top
        return (
            f"按方法彙整後，整數串接的最高 Pose AP 是 {float(r['AP']):.3f}，"
            f"使用 {r['yolo']} 搭配 {r['mamba']}，兩個封裝共 {float(r['bytes']) / 1e6:.3f} MB。"
            "這是觀察到的排序，不能直接解讀成優於其他方法。"
        )

    def peak(self):
        best = self.top_single
        family = self.families[best["family"]]
        rows = csv.DictReader(
            io.StringIO(self.read(C + "/audit/pairwise.csv").decode("utf-8-sig"))
        )
        pair = next(
            x for x in rows if {x["left"], x["right"]} == {"reference", best["id"]}
        )
        sign = 1 if pair["left"] == best["id"] else -1
        diff = sign * float(pair["AP"])
        if abs(diff - (float(best["AP"]) - self.original)) > 1e-8:
            raise ValueError("Single observation must match its pairwise contrast")
        lo, hi = sorted(sign * float(pair[k]) for k in ("AP_low", "AP_high"))
        size = float(best["bytes"]) / 1e6
        seed = (
            f"同設定三次平均 {decimal(family['AP'])}，範圍 {decimal(family['min_AP'])} 至 {decimal(family['max_AP'])}。"
            if int(family["trials"]) == 3
            else "這套設定只有一次評分。"
        )
        return (
            f"單次最高為 {best['id']}，串接 AP {decimal(best['AP'])}，兩份權重共 {size:.3f} MB。{seed}"
            f"該次相對原版差 {signed(diff)} 點，逐圖配對的 95% 區間 [{signed(lo)}, {signed(hi)}]。"
            "這是從全部結果挑出的單次觀察，該區間未校正選取最高分的影響。"
        )


def options(parser):
    parser.add_argument("--archive", type=Path, default=TARGET)
    parser.add_argument("--preview", type=Path)


def load_report(args):
    from .materials import ARCHIVE

    return Study(ARCHIVE if args.preview else args.archive, args.preview)
