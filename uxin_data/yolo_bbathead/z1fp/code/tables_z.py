"""Separate, printable numerical tables. All values are read from the published CSVs."""

import sys

from matplotlib.patches import Rectangle
from plot_z import BASE, DEST, GREEN, INK, PREVIEW, VIOLET, PdfPages, np, plt, rows

CJK = ["DejaVu Sans", "Droid Sans Fallback"]


def page(pdf, title, subtitle, headers, blocks, widths, note):
    widths = np.array(widths) / sum(widths)
    xs = 0.042 + 0.916 * np.r_[0.0, np.cumsum(widths)]
    fig = plt.figure(figsize=(12.7, 8.3))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def text(x, y, s, **opts):
        return ax.text(x, y, s, va="center", fontfamily=CJK, **opts)

    text(0.042, 0.935, title, fontsize=19, color=INK, weight="bold")
    text(0.042, 0.885, subtitle, fontsize=11, color=BASE)
    top = 0.841
    n = sum(map(len, blocks))
    h = min(0.063, 0.713 / (n + 1 + max(0, len(blocks) - 1) * 0.25))
    cells = []

    def line(values, pos, head=False, stripe=False):
        if head or stripe:
            ax.add_patch(
                Rectangle(
                    (xs[0], pos - h),
                    xs[-1] - xs[0],
                    h,
                    facecolor=INK if head else "#f1f5f8",
                    edgecolor="none",
                )
            )
        assert len(values) == len(headers)
        for i, s in enumerate(values):
            left = i == 0
            x = xs[i] + 0.009 if left else xs[i + 1] - 0.009
            color = "white" if head else INK
            if left and not head:
                color = GREEN if s.startswith("C") else VIOLET
            label = text(
                x,
                pos - h * 0.51,
                s,
                fontsize=10.9 if not head else 10.4,
                color=color,
                ha="left" if left else "right",
                weight="bold" if head or left else "normal",
            )
            cells.append((label, widths[i] * 0.916 - 0.013))
        return pos - h

    y = line(headers, top, True)
    for i, block in enumerate(blocks):
        if i:
            y -= h * 0.25
        for j, entry in enumerate(block):
            y = line(entry, y, stripe=bool(j % 2))
        ax.plot([xs[0], xs[-1]], [y, y], lw=0.8, color="#bdcbd3")
    text(0.042, 0.068, note, color=BASE, fontsize=10.5)
    text(
        0.958,
        0.068,
        str(pdf.get_pagecount() + 1),
        color=BASE,
        fontsize=10.5,
        ha="right",
    )
    fig.canvas.draw()
    render = fig.canvas.get_renderer()
    for t, w in cells:
        assert t.get_window_extent(renderer=render).width < w * fig.bbox.width, (
            t.get_text(),
            w,
        )
    pdf.savefig(fig)
    plt.close(fig)


def nums(r, keys):
    return [f"{float(r[k]):.3f}" for k in keys]


def groups(items, fn):
    return [[fn(r) for r in items if int(r["bits"]) == b] for b in (7, 6, 5, 4)]


def main(preview=False, include_branches=True):
    main = rows(PREVIEW / "dev.csv" if preview else DEST / "results.csv")
    assert len(main) == 16
    with PdfPages(
        (PREVIEW if preview else DEST) / "tables.pdf", metadata={"CreationDate": None}
    ) as pdf:
        for view, label in (("", "原圖"), ("mirror_", "水平翻轉")):
            if preview and view:
                continue

            def values(r, prefix=view):
                return [
                    r["model"],
                    *nums(
                        r,
                        [
                            prefix + k
                            for k in (
                                "person_AP",
                                "ball_AP",
                                "bat_AP",
                                "ball_F1",
                                "bat_F1",
                                "endpoints",
                                "mlb_AP",
                                "mlb_F1",
                            )
                        ],
                    ),
                ]

            page(
                pdf,
                "球與球棒頭    /    " + label + "評分",
                "固定 C6 / H5 / C7，僅替換第四區。BBAT 開發集 600 張，MLB 開發集 256 張，人框開發集 384 張。",
                [
                    "配置",
                    "人框 AP",
                    "球 AP",
                    "球棒 AP",
                    "球 F1",
                    "球棒 F1",
                    "端點命中率",
                    "MLB 球 AP",
                    "MLB 球 F1",
                ],
                groups(main, values),
                [1.55, 1, 0.93, 1, 0.92, 1, 1.22, 1.21, 1.2],
                "AP 採 IoU 0.50 至 0.95，單位為點。F1 與端點命中率為百分制。校正沿用 W8 教師，修正強度為 70%。",
            )
        if preview:
            return
        idx = {r["run"]: r for r in main}

        def costs(r):
            return [
                r["model"],
                r["changed_codes"],
                r["changed_scales"],
                f"{int(r['head_weight_B']):,}",
                f"{int(r['qms_bytes']):,}",
                *nums(
                    r, ("qms_mib", "view_loss", "mirror_view_loss", "selection_loss")
                ),
            ]

        page(
            pdf,
            "容量與七項指標的綜合損失",
            "權重碼流只計球與球棒頭。整包為裁去多餘人框分類後的 YOLO 封裝，INT16 查表容量另列。",
            [
                "配置",
                "調整碼值",
                "調整尺度",
                "頭權重 B",
                "整包 B",
                "整包 MiB",
                "原圖損失",
                "翻轉損失",
                "綜合損失",
            ],
            groups(main, costs),
            [1.58, 1, 1, 1.24, 1.33, 1.03, 1, 1, 1],
            "損失越低越好。各視角依七項運動指標相對全 W8 的退步量計算，再加權原圖 65% 與翻轉 35%。",
        )
        contrasts = rows(DEST / "audit/intervals.csv")

        def delta(r):
            values = [r["model"]]
            for comp in [r["parent"], "vh6"]:
                for metric in ("ball_AP", "bat_AP"):
                    a = next(
                        i
                        for i in contrasts
                        if i["run"] == r["run"]
                        and i["ref"] == comp
                        and i["view"] == "dev"
                        and i["metric"] == metric
                    )
                    values.append(
                        f"{float(a['delta']):+.3f}   [{float(a['lower95']):+.3f}, {float(a['upper95']):+.3f}]"
                    )
            return values

        page(
            pdf,
            "校正後的原圖 AP 差與 95% 配對區間",
            "前兩欄與同方法、同位元的未校正版比較。後兩欄統一減去 H6。正值表示校正後的 AP 較高。",
            [
                "校正後",
                "球與原配置之差",
                "球棒與原配置之差",
                "球與 H6 之差",
                "球棒與 H6 之差",
            ],
            groups([r for r in main if r["calibration"] == "Z1FP"], delta),
            [1.48, 2.23, 2.23, 2.23, 2.23],
            "以 BBAT 的 232 個來源群組配對重抽 2,000 次。區間未校正多重比較，跨過 0 不代表兩者等效。",
        )
        if not include_branches:
            return
        branch = rows(DEST / "audit/branches.csv")

        def branch_row(r):
            label = (
                r["method"]
                + "6  "
                + {
                    "cls": "只校正分類",
                    "box": "只校正框",
                    "base": "原始",
                    "Z1FP": "完整校正",
                }[r["calibration"]]
            )
            return [
                label,
                *nums(
                    r,
                    (
                        "ball_AP",
                        "bat_AP",
                        "mirror_ball_AP",
                        "mirror_bat_AP",
                        "endpoints",
                    ),
                ),
                r["ball_misses"],
                r["ball_false_positives"],
                *nums(r, ("selection_loss",)),
            ]

        page(
            pdf,
            "6 bit 分支拆解    /    探索性對照",
            "同一份 Z1FP 權重分別只保留分類或框回歸的修正。完整校正另含端點。這 4 組追加對照獨立呈現。",
            [
                "配置",
                "球 AP",
                "球棒 AP",
                "翻轉球 AP",
                "翻轉球棒 AP",
                "端點命中率",
                "球漏檢",
                "球誤報",
                "綜合損失",
            ],
            [
                [
                    branch_row(idx[base]),
                    *[branch_row(r) for r in branch if r["parent"] == base],
                    branch_row(
                        next(
                            r
                            for r in main
                            if r["parent"] == base and r["calibration"] == "Z1FP"
                        )
                    ),
                ]
                for base in ("vp6", "vh6")
            ],
            [1.85, 0.91, 1, 1.12, 1.27, 1.25, 0.93, 0.93, 1.07],
            "漏檢和誤報列出 BBAT 原圖的數量，信心門檻為 0.275。AP 同時考慮多個門檻。",
        )

        by_iou = {(r["run"], r["field"]): r for r in rows(DEST / "audit/iou.csv")}
        assert len(by_iou) == 2 * (len(main) + len(branch))

        def changes(r):
            out = [r["model"]]
            for field in ("ball", "bat"):
                after = by_iou[r["run"], field]
                before = by_iou[r["parent"], field]
                keys = [f"AP{i}" for i in range(50, 96, 5)]
                diff = np.array([float(after[k]) - float(before[k]) for k in keys])
                point = float(r[field + "_AP"]) - float(idx[r["parent"]][field + "_AP"])
                assert abs(diff.mean() - point) < 1e-7
                out.extend(
                    f"{v:+.3f}" for v in (diff[:6].mean(), diff[6:].mean(), point)
                )
            return out

        page(
            pdf,
            "框要多準才算命中    /    原圖 AP 變化",
            "每欄都用 Z1FP 減去相同方法與位元的原始值。IoU 越高，預測框與標註框需要重疊得越完整。",
            [
                "校正後",
                "球 0.50–0.75",
                "球 0.80–0.95",
                "球總計",
                "球棒 0.50–0.75",
                "球棒 0.80–0.95",
                "球棒總計",
            ],
            groups([r for r in main if r["calibration"] == "Z1FP"], changes),
            [1.5, 1.41, 1.41, 1.0, 1.58, 1.58, 1.04],
            "前段含 6 個門檻，後段含 4 個門檻，間隔均為 0.05。總計是全部 10 個門檻的平均差。分段僅用於診斷。",
        )


if __name__ == "__main__":
    main(sys.argv[1:] == ["preview"], sys.argv[1:] != ["main"])
