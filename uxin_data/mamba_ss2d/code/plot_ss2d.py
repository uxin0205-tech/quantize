"""Render three SS2D figures and the separate score table using the Backbone style."""

import csv
import sys

import ss2d

sys.path.insert(0, str(ss2d.REF / "code"))
from plot import render

# Expand the main AP cluster and show P7's higher AP75 above a break.
BANDS = {
    "AP": (
        (70.214, 70.459, 0.05, 5, 0.23),
        (70.470, 70.726, 0.02, 4, 0.77),
    ),
    "AP50": ((87.785, 87.860, 0.005, 5, 1),),
    "AP75": (
        (77.824, 77.991, 0.01, 5, 0.86),
        (78.690, 78.736, 0.02, 4, 0.14),
    ),
}


def paired_table():
    path = ss2d.DEST / "backbone_delta.csv"
    if not path.is_file():
        return ""
    with path.open(encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    assert [p["ss2d"].lower() for p in pairs] == list(ss2d.RUNS)
    rows = []
    for item in pairs:
        tag = item["ss2d"]
        a, b = float(item["H5_AP"]), float(item["N5_AP"])
        lo, hi = (float(item["N5_minus_H5_AP_95_" + x]) for x in ("low", "high"))
        deltas = "".join(
            f"<td>{float(item['N5_minus_H5_' + m]):+.4f}</td>" for m in ss2d.METRICS
        )
        rows.append(
            f'<tr><th scope="row">{tag}</th><td>{a:.4f}</td><td>{b:.4f}</td>'
            f"{deltas}<td>[{lo:+.4f}, {hi:+.4f}]</td></tr>"
        )
    return (
        """<style>
    details{margin:12px 0 20px}summary{cursor:pointer;font-weight:650;color:#175d9a}
    details p{margin:10px 0}details div{overflow-x:auto}
    table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}
    th,td{white-space:nowrap;text-align:right;padding:5px 8px}
    thead{background:#223b51;color:white}th:first-child{text-align:left}
    tbody tr:nth-child(even){background:#f0f4f8}
    tbody tr:nth-child(6n+2){border-top:2px solid #c7d3df}
    tbody tr:hover{background:#dbefeb}
    </style>
    <details><summary>固定 SS2D，比較 Backbone H5 與 N5</summary>
    <p>每列使用相同的 SS2D 設定。Δ 代表 N5 減 H5，正值表示 N5 較高。第一列是 SS2D W8 基準。</p>
    <div><table aria-label="Backbone H5 與 N5 在相同 SS2D 設定下的分數差">
    <thead><tr><th>SS2D</th><th>H5 AP</th><th>N5 AP</th>
    <th>Δ AP</th><th>Δ AP50</th><th>Δ AP75</th><th>Δ AP 的 95% 區間</th></tr></thead>
    <tbody>"""
        + "".join(rows)
        + """</tbody></table></div>
    <p>以 5,000 張原圖為單位配對重抽 10,000 次。每列分別計算 95% 區間，未校正多重比較。</p>
    <a href="backbone_delta.csv">下載完整差值 CSV</a></details>"""
    )


if __name__ == "__main__":
    render(
        ss2d,
        BANDS,
        "SS2D",
        f"Backbone {ss2d.BACKBONE.upper()}, Transformer and Readout at W8",
        fixed=f"Backbone {ss2d.BACKBONE.upper()}",
        comparison=paired_table(),
        decimals=4,
    )
