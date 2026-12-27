"""Check the four-region report from public files only. No GPU or training data."""

import csv
import io
import math
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

Y, M, C = "01-YOLO", "02-MambaPose", "03-Combined"
REGIONS = {
    Y: ("backbone", "neck", "detect", "pose"),
    M: ("backbone", "ss2d", "transformer", "readout"),
}
METRICS = (
    "ball_AP",
    "ball_F1",
    "bat_AP",
    "bat_F1",
    "endpoints",
    "person_AP",
    "mlb_AP",
    "mlb_F1",
)


def require(condition, *where):
    if not condition:
        raise ValueError(("Invalid quantization evidence", *where))


def near(a, b):
    require(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-8), a, b)


def selection(area, read):
    y = area == Y
    trials = read(area, "development")
    methods = read(area, "method-key")
    by_key = {r["key"]: r for r in trials}
    by_name = {r["method"]: r for r in methods}
    counts = (
        len(by_key),
        len({r["payload_sha256"] for r in trials}),
        sum(bool(r["second_sha256"]) for r in trials),
    )
    require(
        len(trials) == len(by_key)
        and counts == ((449, 447, 31) if y else (1180, 1170, 82)),
        area,
        counts,
    )
    require(
        len(by_name) == len(methods)
        and set(by_name) == {k for t in by_key for k in t.split("_")},
        area,
        "code index",
    )
    w8 = by_key["w8_w8_w8_w8"]
    tiers = defaultdict(list)
    for k, r in by_key.items():
        names = [r[z] for z in REGIONS[area]]
        require(
            k == "_".join(names)
            and r["bits"] == "/".join(by_name[n]["bits"] for n in names),
            k,
        )
        for name, zone in zip(names, REGIONS[area], strict=True):
            code = by_name[name]
            require(
                zone in code["regions"].split()
                and code["explanation"]
                and len(code["source_sha256"]) == 64,
                k,
                zone,
            )
        if y:
            drops = [max(0.0, float(w8[m]) - float(r[m])) for m in METRICS]
            near(r["loss"], mean(drops) + 0.35 * max(drops))
        other = r["mirror_loss" if y else "confirmation_AP"]
        require(bool(other) == bool(r["second_sha256"]), k)
        if not r["tier"]:
            require(not r["decision"] and not r["rank"], k)
            continue
        require(int(r["model_bytes"]) <= int(r["limit_bytes"]), k)
        if y:
            score = 0.65 * float(r["loss"]) + 0.35 * float(other)
        else:
            require(r["saturations"] == r["confirmation_saturations"] == "0", k)
            score = (float(r["AP"]) + float(other)) / 2
        near(score, r["decision"])
        tiers[r["tier"]].append((score if y else -score, int(r["model_bytes"]), k))
    expected = (
        {"balanced": 13, "compact": 16}
        if y
        else {"balanced": 14, "compact": 14, "small": 13}
    )
    require({k: len(v) for k, v in tiers.items()} == expected, area, "finalists")
    for items in tiers.values():
        for i, (_, _, key) in enumerate(sorted(items), 1):
            require(int(by_key[key]["rank"]) == i, area, key, i)
    require(
        min(tiers["balanced"])[2] == ("t7_t4_t7_p7" if y else "f6_f4_f6_c7"),
        area,
        "choice",
    )
    tests = read(area, "region-tests")
    require(len(tests) == (38 if y else 171), area, "controlled comparisons")
    groups = defaultdict(list)
    for r in tests:
        if r["zone"]:
            fixed = r["fixed"].split("_")
            require(
                fixed.index("?") == REGIONS[area].index(r["zone"])
                and r["fixed"].replace("?", r["method"]) == r["key"],
                area,
                r["key"],
            )
        if r["metric"] != "loss":
            near(r["score"], r[r["metric"]])
        groups[r["design"], r["zone"], r["fixed"], r["prefer"]].append(r)
    for group, rows in groups.items():
        ordered = sorted(rows, key=lambda r: int(r["rank"]))
        scores = [float(r["score"]) for r in ordered]
        require(
            [int(r["rank"]) for r in ordered] == list(range(1, len(rows) + 1))
            and scores == sorted(scores, reverse=group[-1] == "max"),
            group,
        )


def matrices(area, read):
    rows = read(area, "weight-matrices")
    summary = read(area, "weight-regions")
    hist = read(area, "weight-histogram")
    total = sum(int(r["n"]) for r in rows)
    require(
        len({r["matrix"] for r in rows}) == len(rows)
        and (len(rows), total) == ((153, 19774528) if area == Y else (63, 13077468)),
        area,
    )
    require(
        tuple(r["zone"] for r in summary) == REGIONS[area] and len(hist) == 4 * 48, area
    )
    for r in summary:
        z = r["zone"]
        group = [v for v in rows if v["zone"] == z]
        bins = [v for v in hist if v["zone"] == z]
        n = int(r["n"])
        require(
            len(group) == int(r["matrices"])
            and sum(int(v["n"]) for v in group) == n == sum(int(v["n"]) for v in bins),
            z,
        )
        require(len(bins) == 48 and len(set(r["t4_grid"].split())) == 16, z)
        for j, b in enumerate(bins):
            near(b["left"], j / 4 - 6)
            near(b["right"], (j + 1) / 4 - 6)
            near(b["share_pct"], 100 * int(b["n"]) / n)
        near(r["share_pct"], 100 * n / total)
        for key in ("near_zero", "tail"):
            near(r[key + "_pct"], 100 * sum(int(v[key]) for v in group) / n)
        near(
            r["tail_energy_pct"],
            100
            * sum(float(v["w8_tail_energy"]) for v in group)
            / sum(float(v["w8_energy"]) for v in group),
        )
        for name, value in r.items():
            if name.startswith("median_") and value:
                near(value, median(float(v[name[7:]]) for v in group))


def curves(read):
    """Match every plotted trajectory to its fit, seed, integer hash and two endpoint metrics."""
    neck = read(Y, "fusion-fit")
    fits = read(M, "grid-fit")
    epochs = read(M, "grid-epochs")
    seeds = (1221, 1222, 1223)

    def key(r):
        return r["arm"], int(r["seed"])

    require(
        len(neck) == 15
        and {key(r) for r in neck}
        == {
            (a, s)
            for a in ("scale", "weight", "joint", "person", "roll")
            for s in seeds
        }
        and len({r["qms"] for r in neck}) == len(neck),
        "YOLO seeds",
    )
    for r in neck:
        require(
            int(r["steps"]) == 404
            and int(r["parameters"]) == 7416064
            and int(r["groups"]) == 110336
            and int(r["codes"]) <= int(r["effective_weights"]) <= 7416064
            and all(0 < float(r[f"holdout_nmse_{t}"]) < 1 for t in range(5)),
            key(r),
        )
    arms = ("us", "uw", "uj", "df", "dm", "ds", "dt", "db", "dr")
    curves = {(*key(r), int(r["epoch"])): r for r in epochs}
    tags = {(*key(r), r["zone"]): r for r in fits}
    require(
        len(curves) == len(epochs) == 243 and len(tags) == len(fits) == 81,
        "MambaPose trajectories",
    )
    require(
        len({r["qms"] for r in fits}) == 27
        and {key(r) for r in fits} == {(a, s) for a in arms for s in seeds},
        "MambaPose seeds",
    )
    beginnings = {}
    for (a, s, z), f in tags.items():
        require(
            z in {"backbone", "ss2d", "transformer"}
            and int(f["steps"]) == 392
            and int(f["fit"]) + int(f["check"]) == 2048,
            a,
            s,
            z,
        )
        if a == "df":
            require(int(f["changed_codes"]) == 0, "fixed codes", s, z)
        for t in range(9):
            r = curves[a, s, t]
            require(
                all(r[k] == f[k] for k in ("tag", "fit_sha", "check"))
                and 0 < float(r["vector_nmse"]) < 1
                and 0 <= float(r["changed_cell_fraction"]) <= 1,
                a,
                s,
                z,
                t,
            )
            if t in (0, 8):
                part = "initial" if t == 0 else "final"
                near(r["vector_nmse"], f[part + "_nmse"])
                near(r["changed_cell_fraction"], f[part + "_cell_change"])
        v = curves[a, s, 0]["vector_nmse"]
        require(
            beginnings.setdefault((a[0], s), v) == v, "different starting error", a, s
        )


def check_matched(read):
    """Only finished jobs may fill a cell. Reuse identical controls across seeds."""
    tasks = read(C, "jobs")
    completed = {r["task"]: r["sha256"] for r in tasks if r["status"] == "done"}
    fitted = {r["tag"]: r["qms"] for r in read(M, "grid-fit")}
    original = {r["id"]: r for r in read(Y, "fusion-results")}
    pose_results = [r for r in read(M, "grid-results") if r["seed"]]
    for rec in pose_results:
        tag = rec["pose"]
        job = "pose_fit pose " + rec["arm"] + " " + rec["seed"]
        require(
            tag == "p27" + rec["arm"] + rec["seed"]
            and rec["id"] == "compact-" + tag
            and rec["boxes"] == "10750"
            and fitted[tag] == rec["pose_sha"]
            and completed[job] == rec["scores_sha"]
            and 0 < float(rec["AP"]) < 100,
            job,
        )
        original[rec["id"]] = rec
    require(
        len({r["pose"] for r in pose_results})
        == len(pose_results)
        == sum(t.startswith("pose_fit pose ") for t in completed),
        "MambaPose receipts",
    )
    pairs = read(C, "pairs")
    cells = {(r["family"], r["seed"], r["condition"]): r for r in pairs}
    require(len(cells) == len(pairs), "duplicate paired cell")
    by_det, by_pose, unique = {}, {}, {}
    for s in ("1221", "1222", "1223"):
        for f, d, p, m in (
            ("lsq4", "ynlsq4", "lsq4", "p27uj" + s),
            ("deployment", "compact", "w6467", "p27db" + s),
        ):
            for cond in ("baseline", "yolo", "mamba", "both"):
                det, pose = (
                    ("n27j" + s if cond in ("yolo", "both") else d),
                    (m if cond in ("mamba", "both") else p),
                )
                code = det + "-" + pose
                job = "pose_fit pair " + det + " " + pose
                cell = cells.pop((f, s, cond), None)
                new = job in completed
                if not new and code not in original:
                    require(cell is None, "unexpected incomplete cell", s, f, cond)
                    continue
                require(
                    cell
                    and cell["code"] == code
                    and cell["det"] == det
                    and cell["pose"] == pose
                    and cell["new"] == str(new),
                    code,
                )
                if new:
                    require(cell["scores_sha"] == completed[job], job)
                else:
                    prior = original[code]
                    for k in ("scores_sha", "det_sha", "pose_sha", "matches", "boxes"):
                        require(prior[k] == cell[k], code, k)
                    near(prior["AP"], cell["AP"])
                det_key = (cell["det_sha"], cell["detections_sha"], cell["boxes"])
                result = (cell["scores_sha"], cell["AP"])
                require(
                    by_det.setdefault(det, det_key) == det_key
                    and by_pose.setdefault(pose, cell["pose_sha"]) == cell["pose_sha"]
                    and unique.setdefault(code, result) == result,
                    code,
                )
    require(
        not cells
        and len({r["code"] for r in pairs if r["new"] == "True"})
        == sum(t.startswith("pose_fit pair ") for t in completed),
        "paired receipts",
    )
    print(
        f"已比對 {len(pose_results)} 次固定人框評分和 {len(unique)} 份雙模型配對結果。"
    )


def check(root, archive):
    def read(area, name):
        file = name + ".csv"
        folder = (
            "guide"
            if area + "/guide/" + file in archive.namelist()
            else ("checks" if area == C and name not in ("jobs", "pairs") else "1227")
        )
        local = root / area / "data"
        if area == C and name in ("jobs", "pairs"):
            local = local / "1227"
        raw = (local / file).read_bytes()
        require(raw == archive.read(f"{area}/{folder}/{file}"), area, file)
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

    for area in REGIONS:
        selection(area, read)
        matrices(area, read)
    curves(read)
    check_matched(read)
    read(C, "screening")
    runpy.run_path(str(Path(__file__).with_name("guide_diagnostic.py")))["verify"](root)
    scores = {r["id"]: float(r["Pose_AP"]) for r in read(C, "AP")}
    pairs = read(C, "path-pairs")
    counts = Counter(r["family"] for r in pairs)
    require(
        counts == {"cross": 5, "yolo": 9, "mamba": 6, "joint": 5}
        and len({r["contrast"] for r in pairs}) == 25,
        counts,
    )
    radius = {}
    for r in pairs:
        a, b = (
            sum(scores[k] for k in r[key].split(" | ")) for key in ("plus", "minus")
        )
        d = a - b
        near(d, r["delta_Pose_AP"])
        k = r["family"]
        require(
            int(r["family_size"]) == counts[k]
            and int(r["draws"]) == 10000
            and int(r["image_seed"]) == 1213,
            k,
        )
        half = radius.setdefault(k, float(r["simultaneous_high95"]) - d)
        require(half > 0 and float(r["low95"]) <= float(r["high95"]), k)
        near(r["simultaneous_high95"], d + half)
        near(r["simultaneous_low95"], d - half)
    print(
        "已核對 1,629 筆開發配置、216 個矩陣、16 組單區排序、42 次補訓軌跡和 25 項串接差值。"
    )
