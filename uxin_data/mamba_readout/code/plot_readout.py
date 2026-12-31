"""Draw the three Readout curves and an independent numerical table."""

import csv
import json
import sys

import readout_study as study

sys.path.insert(0, str(study.ss2d.REF / "code"))
from plot import render

# Each visible segment lists limits, tick spacing, subdivisions and relative height.
BANDS = {
    "AP": (
        (67.77, 68.81, 0.50, 5, 0.13),
        (70.054, 70.536, 0.10, 5, 0.23),
        (70.574, 70.754, 0.02, 4, 0.64),
    ),
    "AP50": (
        (87.772, 87.805, 0.01, 5, 0.23),
        (87.808, 87.849, 0.005, 5, 0.77),
    ),
    "AP75": (
        (77.415, 77.66, 0.1, 5, 0.14),
        (77.742, 77.854, 0.04, 4, 0.18),
        (77.86, 77.949, 0.01, 5, 0.56),
        (78.708, 78.753, 0.02, 4, 0.12),
    ),
}


def comparison():
    proof = json.loads((study.DEST / "provenance.json").read_bytes())
    choice = json.loads((study.DEST / "selected.json").read_bytes())
    selected = choice["policy"]["readout"]
    chosen = proof["results"][selected]
    assert chosen["model"]["policy"] == choice["policy"]
    assert choice["detector"] == proof["detector"]["profile"]
    baseline = proof["w8"]
    assert baseline["model"]["key"] == study.key(study.BASE)
    size = baseline["model"]["model_bytes"]
    with (study.DEST / "comparison.csv").open(encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    rows = []
    for tag, pair in zip(study.CASES, pairs, strict=True):
        result = proof["results"][tag]
        assert pair["readout"] == tag.upper()
        assert float(pair["AP"]) == result["AP"]
        assert float(pair["AP_W8"]) == baseline["AP"]
        saved = int(pair["bytes_saved_vs_W8"])
        assert (
            size - saved == int(pair["model_bytes"]) == result["model"]["model_bytes"]
        )
        delta = float(pair["delta_AP_vs_W8"])
        assert delta == result["AP"] - baseline["AP"]
        low, high = (float(pair[f"delta_AP_95_{x}"]) for x in ("low", "high"))
        cell = float(pair["cell_change_percent"])
        hit_delta = int(pair["correct_joints_minus_W8"])
        rows.append(
            f'<tr><th scope="row">{tag.upper()}</th><td>{result["AP"]:.4f}</td>'
            f"<td>{delta:+.4f}</td><td>[{low:+.4f}, {high:+.4f}]</td>"
            f"<td>{(size - saved) / 2**20:.3f}</td><td>{saved / 1024:.1f}</td>"
            f"<td>{cell:.2f}%</td><td>{hit_delta:+d}</td></tr>"
        )
    return f"""<style>
    details{{margin:12px 0 20px}}summary{{cursor:pointer;font-weight:650;color:#175d9a}}
    details p{{margin:10px 0}}details div{{overflow-x:auto}}
    table{{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}}
    th,td{{white-space:nowrap;text-align:right;padding:5px 8px}}
    thead{{background:#223b51;color:white}}th:first-child{{text-align:left}}
    tbody tr:nth-child(even){{background:#f0f4f8}}
    tbody tr:nth-child(6n+7){{border-top:2px solid #c7d3df}}
    tbody tr:hover{{background:#dbefeb}}
    </style>
    <p><strong>已選用 Readout {selected.upper()}</strong>　Pose AP {chosen["AP"]:.4f}　
    AP50 {chosen["AP50"]:.4f}　AP75 {chosen["AP75"]:.4f}　
    <a href="selected.json">查看四區設定</a></p>
    <details><summary>與 Readout W8 比較 AP、模型大小與關節定位</summary>
    <p>固定 Backbone N5、SS2D N6 和 Transformer H5。
    Readout W8 的 Pose AP 為 {baseline["AP"]:.4f}，MambaPose 模型為 {size / 2**20:.3f} MiB。</p>
    <div><table aria-label="相對 Readout W8 的 AP 差值與模型大小">
    <thead><tr><th>Readout</th><th>Pose AP</th><th>Δ AP</th>
    <th>Δ AP 的 95% 區間</th><th>模型 (MiB)</th><th>節省 (KiB)</th><th>候選格不同</th><th>命中數差</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
    <p>Δ AP 為各組減去 W8。以原圖為單位配對重抽 10,000 次，區間未校正多重比較。
    大小統計 MambaPose 匯出檔，包含權重、查表和描述檔，不含 YOLO。</p>
    <p>「候選格不同」指與 W8 選到不同位置的關節比例。選到不同格也可能更接近標註。
    命中數差按 68,215 個有標註的關節計算，距離不超過人物標註面積平方根的 10% 算命中。
    W8 命中 {proof["w8_diagnostics"]["correct_joints"]:,} 個。</p>
    <a href="comparison.csv">下載完整比較表 CSV</a></details>"""


if __name__ == "__main__":
    render(
        study,
        BANDS,
        "Readout",
        "Backbone N5, SS2D N6, Transformer H5",
        fixed="Backbone N5, SS2D N6, Transformer H5",
        comparison=comparison(),
        decimals=4,
    )
