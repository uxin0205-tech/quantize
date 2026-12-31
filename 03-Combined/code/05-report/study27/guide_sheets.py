"""Filterable worksheets for the illustrations, derived only from public files."""

from .explore import table
from .figures import M_NAMES
from .guide import PROJECT, config_label, method_label
from .share import C, M, Y

ZONES = {
    "backbone": "骨幹",
    "neck": "融合區",
    "detect": "人框",
    "pose": "球與球棒",
    "ss2d": "SS2D",
    "transformer": "Transformer",
    "readout": "讀出",
}
STAGES = {
    "four_bit": "只換一區",
    "neck_grid": "融合區初篩",
    "w8_except_one_3": "其餘 W8，試 3 位元",
    "w8_except_one_4": "其餘 W8，試 4 位元",
    "joint_3": "3 位元組合",
    "joint_4": "4 位元組合",
}
TIERS = {
    Y: {"balanced": "2/3 至 75%", "compact": "至多 2/3"},
    M: {"balanced": "60% 至 72%", "compact": "52% 至 60%", "small": "至多 52%"},
}


def source(area, name, project=PROJECT):
    return table(project / area / "data" / (name + ".csv"))


def orientation(add, project=PROJECT):
    regions = []
    codes = []
    for area, title, choice in (
        (Y, "YOLO", "t7_t4_t7_p7"),
        (M, "MambaPose", "f6_f4_f6_c7"),
    ):
        methods = source(area, "method-key", project)
        index = {r["method"]: r for r in methods}
        for r in methods:
            codes.append(
                dict(
                    r,
                    model=title,
                    name=method_label(area, r["method"]),
                    fixed=config_label(area, r["fit_context"]),
                    used="、".join(ZONES[z] for z in r["regions"].split()),
                    base=method_label(area, r["parent"]),
                )
            )
        for r, k in zip(
            source(area, "weight-regions", project), choice.split("_"), strict=True
        ):
            regions.append(
                dict(
                    r,
                    model=title,
                    part=ZONES[r["zone"]],
                    chosen=method_label(area, k),
                    action=index[k]["explanation"],
                )
            )
    add(
        "分區和方法",
        "採用的 8 個區域。近零與尾端分別以組內 RMS 的 0.25 和 3 倍為界。誤差為各矩陣輸入加權誤差的中位數，越低越好。",
        regions,
        "model=模型 part=分區 chosen=採用 matrices=矩陣數 n=權重數 share_pct=權重占比~% near_zero_pct=近零~% tail_pct=尾端~% tail_energy_pct=尾端平方占比~% action=實際操作 median_w4_input_pct=W4~誤差~% median_lsq4_input_pct=LSQ4~誤差~% median_sd4_input_pct=SD4~誤差~% median_lssd4_input_pct=LSSD4~誤差~% median_f4_input_pct=F4~誤差~% median_t4_input_pct=T4~誤差~%",
    )
    add(
        "方法代碼",
        "先依模型篩選，再查代碼。相同字母可能有不同作用。每列是一組特定設定，包含不同位元和控制組。",
        codes,
        "model=模型 name=代碼 bits=位元 category=類別 explanation=實際操作 used=實測區域 base=出發方法 fixed=校正時配置",
    )


def selection(add, area, project=PROJECT):
    y = area == Y
    label = "01 YOLO" if y else "02 MambaPose"
    index = {r["method"]: r for r in source(area, "method-key", project)}
    data = source(area, "region-tests", project)
    stats = {r["zone"]: r for r in source(area, "weight-regions", project)}
    for r in data:
        for proxy in ("weight", "input", "full"):
            r[proxy] = stats.get(r["zone"], {}).get(
                "median_" + r["method"] + "_" + proxy + "_pct", ""
            )
        r.update(
            stage=STAGES[r["design"]],
            part=ZONES.get(r["zone"], "多區"),
            name=method_label(area, r["method"]),
            setup=config_label(area, r["fixed"] or r["key"]),
            action=index[r["method"]]["explanation"] if r["method"] else "見配置欄",
            aim={"loss": "綜合損失 ↓", "AP": "標註框 AP ↑", "person_AP": "人框 AP ↑"}[
                r["metric"]
            ],
        )
    add(
        label + " 初篩",
        "先篩同一實驗及區域。問號是唯一換掉的分區，其他三區固定。各小組獨立排名，勿跨指標比較。",
        data,
        "stage=實驗 part=區域 setup=固定條件或完整配置 rank=組內排名 name=方法 aim=比較指標 score=成績 weight=權重誤差~% input=組內誤差~% full=含跨組誤差~% archive_bytes=權重~B action=實際操作",
    )
    rows = source(area, "development", project)
    for r in rows:
        r["budget"] = TIERS[area].get(r["tier"], "未列決選")
        for z in ZONES:
            if z in r:
                r[z] = method_label(area, r[z])
    rows.sort(
        key=lambda r: (
            list(TIERS[area]).index(r["tier"]) if r["tier"] else 9,
            int(r["rank"] or 0),
            r["key"],
        )
    )
    columns = (
        "backbone=骨幹 neck=融合區 detect=人框 pose=球與球棒 bits=位元 loss=原圖損失 mirror_loss=翻轉損失 decision=加權損失"
        if y
        else "backbone=骨幹 ss2d=SS2D transformer=Transformer readout=讀出 bits=位元 AP=開發~AP confirmation_AP=確認~AP decision=平均~AP"
    )
    if y:
        extra = " person_AP=人框~AP ball_AP=球~AP ball_F1=球~F1 bat_AP=球棒~AP bat_F1=球棒~F1 endpoints=端點 mlb_AP=MLB~AP mlb_F1=MLB~F1"
        note = "固定三欄，篩選第四欄。損失越小越好，原圖占 65%，翻轉占 35%。人框評分沿用搜尋條件，與單類別初篩分開。"
    else:
        extra = " saturations=開發飽和次數 confirmation_saturations=確認飽和次數"
        note = "固定三欄，篩選第四欄。標註人框的 AP 越高越好。決選兩批各占一半，按各容量區間排名。空白不補零。"
    add(
        label + " 決選",
        note,
        rows,
        columns + " budget=容量上限組 rank=組內排名 model_bytes=搜尋權重~B" + extra,
    )


def paired(add, project=PROJECT):
    check = source(C, "screening", project)
    for rec in check:
        lo, hi = rec["winner_proxy_rank"], rec["winner_proxy_rank_end"]
        rec.update(
            model="YOLO" if rec["area"] == Y else "MambaPose",
            title=STAGES[rec["design"]],
            part=ZONES[rec["zone"]],
            menu_label="全部" if rec["menu"] == "all" else "共同六種",
            type_label={
                "weight": "只看權重",
                "input": "加入組內輸入",
                "full": "保留跨組項",
            }[rec["proxy"]],
            position=lo if lo == hi else f"{lo}–{hi}",
            predicted=method_label(rec["area"], rec["picked"]),
            observed=method_label(rec["area"], rec["winner"]),
            aim={"loss": "損失 ↓", "person_AP": "人框 AP ↑", "AP": "標註框 AP ↑"}[
                rec["metric"]
            ],
        )
    add(
        "03 選法驗證",
        "固定條件下比較誤差排序與實測。命中率欄比較候選每一對的排序，平手算半對。全部和共同六種會共用資料。",
        check,
        "model=模型 part=分區 title=實驗 menu_label=候選範圍 options=候選數 type_label=按什麼排序 predicted=誤差最小 observed=實測第一 position=實測第一的誤差排名 aim=評分指標 gap=相差 pair_agreement_pct=排序命中率~% pairs=對數 correct=相符 ties=平手 wrong=不符",
    )
    rows = source(C, "path-pairs", project)
    for r in rows:
        r["group"] = {
            "cross": "兩模型互換",
            "yolo": "YOLO 融合區",
            "mamba": "MambaPose",
            "joint": "部署取捨",
        }[r["family"]]
        r["question"] = {
            "pose_given_w8_yolo": "W8 找人，改姿態",
            "pose_given_compact_yolo": "6/4/6/6 找人，改姿態",
            "yolo_given_w8_pose": "W8 姿態，改偵測",
            "yolo_given_6467_pose": "6/4/6/7 姿態，改偵測",
            "interaction": "交互作用",
            "TMF_minus_TMT": "只換 Transformer，F4 減 T4",
            "TMF_minus_TTT": "T4 / M4 / F4 減三區 T4",
            "compact_minus_all_T4_YOLO": "6/4/6/6 減全區 T4",
            "7477_minus_6466": "7/4/7/7 減 6/4/6/6",
            "7477_minus_W8": "7/4/7/7 減 W8",
            "7477_6467_minus_original": "採用組減原系統",
            "7477_6467_minus_W8_pair": "採用組減雙 W8",
        }.get(
            r["contrast"],
            r["contrast"].replace("scan_", "SS2D ").replace("_minus_", " 減 "),
        )
    add(
        "03 串接差值",
        "同一批 5,000 張影像配對重抽 10,000 次。列出逐項和同組共同 95% 區間。均為固定模型事後分析。",
        rows,
        "group=比較範圍 question=變動 delta_Pose_AP=Pose~AP~差 low95=逐項下限 high95=逐項上限 simultaneous_low95=共同下限 simultaneous_high95=共同上限 family_size=組內項數 plus=加總的組合 minus=扣掉的組合",
    )


def training(project=PROJECT):
    """Join only completed runs, with the later full table using the same fields."""
    if not (project / M / "data/grid-fit.csv").is_file():
        return []
    fits = source(M, "grid-fit", project)
    verified = {}
    results = project / M / "data/grid-results.csv"
    if results.exists():
        for r in table(results):
            if not r["seed"]:
                continue
            key = r["arm"], int(r["seed"])
            if key in verified or r["boxes"] != "10750" or r["det"] != "compact":
                raise ValueError(("Unexpected COCO record", key))
            verified[key] = r
    rows = []
    for arm, label in M_NAMES.items():
        for seed in (1221, 1222, 1223):
            group = [r for r in fits if r["arm"] == arm and int(r["seed"]) == seed]
            if (
                len(group) != 3
                or {r["zone"] for r in group} != {"backbone", "ss2d", "transformer"}
                or len({r["qms"] for r in group}) != 1
            ):
                raise ValueError(("Missing region", arm, seed))
            fit = group[0]
            score = verified.pop((arm, seed), None)
            if score and (
                fit["qms"] != score["pose_sha"]
                or fit["tag"] != score["pose"]
                or not score["AP"]
            ):
                raise ValueError(("Different fitted checkpoint", arm, seed))
            rows.append(
                {
                    **fit,
                    "method": label,
                    "AP": float(score["AP"]) if score else None,
                    "baseline": "LSQ4" if arm.startswith("u") else "T4 / M4 / F4",
                }
            )
    if verified or len(fits) != 81:
        raise ValueError("Unexpected checkpoint")
    return rows


def coordinates(add, project=PROJECT):
    add(
        "02 座標監督",
        "前三區 3 位元，讀出 W8。以固定 10,750 個預測框評估串接，標註框開發與確認另列。",
        source(M, "coordinate-scores", project),
        "method=監督 seed=種子 AP=串接~AP AP75 wrists=手腕~PCK dev=開發~AP confirmation=確認~AP epoch=選定輪次 m04_bytes=姿態權重~B p90_px=座標偏差~P90 switch_pct=換格~%",
    )


def matched(project=PROJECT):
    """One row per declared seed. Do not calculate an effect from missing cells."""
    src = project / C / "data/1227/pairs.csv"
    if not src.is_file():
        return []
    data = table(src)
    observations = {
        (r["family"], int(r["seed"]), r["condition"]): float(r["AP"]) for r in data
    }
    if len(observations) != len(data):
        raise ValueError("Multiple scores per planned cell")
    rows = []
    for fam, name in (("lsq4", "同位元"), ("deployment", "部署取捨")):
        for s in (1221, 1222, 1223):
            rows.append(
                {
                    "family": name,
                    "seed": s,
                    **{
                        cond: observations.pop((fam, s, cond), None)
                        for cond in ("baseline", "yolo", "mamba", "both")
                    },
                }
            )
    if observations:
        raise ValueError("Unknown design cell")
    return rows


def primer(project=PROJECT):
    from .workbook import make_tab

    tabs, notes = {}, {}

    def add(name, note, rows, fields):
        tabs[name] = make_tab(rows, fields)
        notes[name] = note

    orientation(add, project)
    selection(add, Y, project)
    add(
        "01 融合區補訓",
        "固定 MambaPose 6/4/6/7，分開看姿態、人框和棒球。種子空白為補訓前對照。",
        source(Y, "fusion-results", project),
        "method=方法 seed=種子 person_AP=人框~AP AP=串接~AP AP75 AR boxes=人框數 BBAT_ball_AP=球~AP BBAT_bat_AP=球棒~AP MLB_ball_F1=MLB~球~F1 s16_bytes=YOLO~B",
    )
    selection(add, M, project)
    coordinates(add, project)
    trials = training(project)
    if trials:
        add(
            "02 格寬補訓",
            "4/4/4/8，9 種設定各訓練 3 次。標註框與 YOLO 人框另列。空白表示此份報告尚無該次串接評分。",
            trials,
            "method=設定 seed=種子 baseline=起點 AP=串接~AP confirmation_AP=標註框~AP initial_nmse=初始誤差 final_nmse=第八輪誤差 bytes=姿態權重~B steps=更新數 fit=擬合人數 check=檢核人數 tag=模型",
        )

    add(
        "02 遮擋驗證",
        "OCHuman 和 COCO 分開判讀。可見與遮擋關節只在標註框內直接比較。",
        source(M, "ochuman", project),
        "det=框來源 pose=姿態模型 arm=設定 seed=種子 boxes=人框數 AP AP50 AP75 AR visible_pck=可見~PCK occluded_pck=遮擋~PCK",
    )
    records = source(C, "system-baseball", project)
    data = {}
    shared = []
    for r in records:
        i = r["組合 ID"]
        size = r["QMS MB"]
        data[i] = {
            "AP": float(r["Pose AP"]),
            "dAP": float(r["差原版"]),
            "F1": float(r["姿態 F1"]),
            "bytes": round(float(size) * 1e6) if size else None,
            "saving": float(r["省下 %"]) if size else None,
            "boxes": int(r["人框數"]),
        }
        shared.append(
            dict(
                r,
                key=i,
                yolo=config_label(Y, r["YOLO 配置"]),
                pose=config_label(M, r["M04 配置"]),
                ap=r["Pose AP"],
                mb=r["QMS MB"],
                ybits=r["YOLO 位元"],
                mbits=r["M04 位元"],
                person=r["人框 AP"],
                ball=r["球 AP"],
                bat=r["球棒 AP"],
                mlb=r["MLB 球 F1"],
            )
        )
    add(
        "03 串接成績",
        "原系統與 68 組整數串接。Pose AP 已經包含 YOLO 產出的人框。空欄保留原始紀錄。",
        shared,
        "key=配置名稱 ybits=YOLO~位元 mbits=姿態位元 ap=Pose~AP 差原版 mb=容量~MB 人框數 person=人框~AP ball=球~AP bat=球棒~AP mlb=MLB~球~F1 yolo=YOLO~配置 pose=姿態配置",
    )
    pairs = matched(project)
    if pairs:
        add(
            "03 雙模型替換",
            "同位元從兩邊的 LSQ4 開始，部署取捨從 6/4/6/6 和 6/4/6/7 開始。起點共用，空白為尚未驗證的格子。各欄為串接 Pose AP。",
            pairs,
            "family=對照 seed=種子 baseline=起點 yolo=只換~YOLO mamba=只換姿態 both=都換",
        )
    paired(add, project)
    return {"runs": data}, tabs, notes
