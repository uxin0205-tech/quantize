"""Draw the three Transformer curves and an independent numerical table."""

import csv
import json
import sys

import transformer_study as study

sys.path.insert(0, str(study.ss2d.REF / "code"))
from plot import render

# Each visible segment lists limits, tick spacing, subdivisions and relative height.
BANDS = {
    "AP": (
        (69.888, 69.976, 0.05, 5, 0.115),
        (70.348, 70.554, 0.05, 5, 0.235),
        (70.586, 70.724, 0.02, 4, 0.65),
    ),
    "AP50": ((87.788, 87.837, 0.005, 5, 1),),
    "AP75": (
        (77.822, 77.836, 0.005, 5, 0.16),
        (77.896, 77.989, 0.01, 5, 0.71),
    ),
}


def comparison():
    proof = json.loads((study.DEST / "provenance.json").read_bytes())
    baseline = proof["w8"]
    assert baseline["model"]["key"] == study.key(study.BASE)
    size = baseline["model"]["model_bytes"]
    with (study.DEST / "comparison.csv").open(encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    rows = []
    for tag, pair in zip(study.CASES, pairs, strict=True):
        result = proof["results"][tag]
        assert pair["transformer"] == tag.upper()
        assert float(pair["AP"]) == result["AP"]
        assert float(pair["AP_W8"]) == baseline["AP"]
        saved = int(pair["bytes_saved_vs_W8"])
        assert (
            size - saved == int(pair["model_bytes"]) == result["model"]["model_bytes"]
        )
        delta = float(pair["delta_AP_vs_W8"])
        assert delta == result["AP"] - baseline["AP"]
        low, high = (float(pair[f"delta_AP_95_{x}"]) for x in ("low", "high"))
        rows.append(
            f'<tr><th scope="row">{tag.upper()}</th><td>{result["AP"]:.4f}</td>'
            f"<td>{delta:+.4f}</td><td>[{low:+.4f}, {high:+.4f}]</td>"
            f"<td>{(size - saved) / 2**20:.3f}</td><td>{saved / 1024:.1f}</td></tr>"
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
    <details><summary>與 Transformer W8 比較 AP 差值和模型大小</summary>
    <p>固定 Backbone N5、SS2D N6 和 Readout W8。
    Transformer W8 的 Pose AP 為 {baseline["AP"]:.4f}，MambaPose 模型為 {size / 2**20:.3f} MiB。</p>
    <div><table aria-label="相對 Transformer W8 的 AP 差值與模型大小">
    <thead><tr><th>Transformer</th><th>Pose AP</th><th>Δ AP</th>
    <th>Δ AP 的 95% 區間</th><th>模型 (MiB)</th><th>節省 (KiB)</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
    <p>Δ AP 為各組減去 W8。以原圖為單位配對重抽 10,000 次，區間未校正多重比較。
    大小統計 MambaPose 匯出檔，包含權重、查表和描述檔，不含 YOLO。</p>
    <a href="comparison.csv">下載差值與模型大小 CSV</a></details>"""


if __name__ == "__main__":
    render(
        study,
        BANDS,
        "Transformer",
        "Backbone N5, SS2D N6, Readout W8",
        fixed="Backbone N5, SS2D N6",
        comparison=comparison(),
        decimals=4,
    )
