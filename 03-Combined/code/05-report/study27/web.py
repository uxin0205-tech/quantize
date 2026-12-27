"""Publish one portable report with all figures, trial contrasts and downloads built in."""

import argparse
import base64
import json
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup

from final06.protocol import ROOT

from .overview import (
    PDF,
    WEB,
    C,
    M,
    Y,
    decimal,
    load_report,
    options,
    signed,
)

CHAPTERS = {
    "home": ("研究總覽", "YOLO × MambaPose 整數量化", None),
    "yolo": ("YOLO", "找人更準，姿態也會更準嗎？", "人框投影、裁切加權與球類實驗"),
    "mamba": (
        "MambaPose",
        "SS2D 和 Transformer 如何選擇量化格寬？",
        "低位元座標、選格與 8 種監督方式",
    ),
    "system": (
        "兩者串接",
        "比較同一批影像上的模型組合",
        "前期 68 組模型、12 次交叉評分與整機測速",
    ),
    "lut": ("查表方案", "INT16 基準加 INT8 差值", "原始 25 張表、GPU 計時與平衡版重播"),
    "thesis": (
        "論文與創新",
        "哪些結果能寫進論文？",
        "早期消融、座標介入、論文草稿與文獻",
    ),
    "queue": ("實驗紀錄", "訓練與評分怎麼核對？", "第一階段 164 步與追加 20 步"),
}
CSS = """
#home .topics{margin:22px 0 15px}
#home .topics a{text-decoration:none;line-height:1.65}
#home .topics a:hover{border-color:#6a978d}
#home .downloads{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0 12px}
#home .downloads a{background:white;color:#105c58;font-weight:600;line-height:1.5;padding:10px 17px;text-decoration:none;border:1px solid #a4c5bf;border-radius:8px}
#home .downloads a:first-child{background:var(--green);color:white;border-color:var(--green)}
#home .downloads a:hover{box-shadow:0 1px 5px #17384b29}
[data-paper] .study-figure{border:1px solid var(--line);border-radius:10px;margin:21px 0;max-width:100%;padding:4px;background:white;overflow:auto}
[data-paper] .study-figure img{display:block;width:100%;max-width:none;max-height:none;margin:0}
[data-paper] .study-figure:focus-visible{outline:3px solid var(--accent)}
[data-paper] .what{background:#eff6f6;border-radius:10px;padding:15px 20px;margin:16px 0}
[data-paper] .what p{margin:6px 0}
[data-paper] .what b{color:var(--green)}
[data-paper] .earlier{margin-top:28px;background:#fcfdfd}
[data-paper] .earlier>summary{color:var(--green)}
[data-paper] .cite{font-size:14px;color:var(--muted)}
[data-paper] .wrap{max-width:100%}
[data-paper] .spaced th:nth-child(2),[data-paper] .spaced td:nth-child(2){text-align:left}
[data-paper] tr.focus td{background:#e7f5ef;color:#105b54;font-weight:600}
[data-paper] .number{font-variant-numeric:tabular-nums}
[data-paper] #flow dl{display:grid;grid-template-columns:138px auto;gap:5px 20px}
[data-paper] #flow dt{font-weight:bold;color:var(--green)}
[data-paper] #flow dd{margin:0}
[data-paper] #lab td{font-variant-numeric:tabular-nums}
[data-paper] .preview-only{border-left:4px solid var(--accent);color:var(--accent);padding:6px 12px}
[data-paper] :is(button,a,input,select,summary):focus-visible{outline:3px solid #ad5826;outline-offset:2px}
@media(max-width:760px){
 [data-paper] .study-figure img{min-width:644px}
 [data-paper] .study-figure:before{content:"左右滑動看完整圖表";display:block;padding:4px 8px;font-size:12px;color:var(--muted);position:sticky;left:0}
 [data-paper] #flow dl{display:block}
 [data-paper] #flow dd{margin:0 0 9px}
 [data-paper] #home .downloads a{flex:1 1 140px;text-align:center;font-size:14px}
 [data-paper] #home h1{letter-spacing:-.65px}
}
@media print {
 [data-paper] .downloads,[data-paper] .earlier:not([open]),#reader button,#reader input{display:none}
 [data-paper] .study-figure img{min-width:0} [data-paper] .study-figure:before{display:none}
 [data-paper] .study-figure{padding:0;overflow:hidden;break-inside:avoid}
}
"""


def encoded(raw, typ):
    return f"data:{typ};base64," + base64.b64encode(raw).decode("ascii")


def download(caption, name, raw, typ):
    return f'<a download="{name}" href="{encoded(raw, typ)}">{escape(caption)}</a>'


def wrap_table(headers, rows, *, left=False, focus=-1):
    items = []
    for i, r in enumerate(rows):
        if len(r) != len(headers):
            raise ValueError((len(headers), r))
        style = ' class="focus"' if i == focus else ""
        cells = "".join("<td>" + escape(str(v)) + "</td>" for v in r)
        items.append("<tr" + style + ">" + cells + "</tr>")
    if not items:
        raise ValueError(headers)
    style = "spaced" if left else ""
    return (
        f'<div class="wrap {style}" tabindex="0"><table><thead><tr>'
        + "".join('<th scope="col">' + escape(t) + "</th>" for t in headers)
        + "</tr></thead><tbody>"
        + "".join(items)
        + "</tbody></table></div>"
    )


def image(doc, area, name):
    key = area + "/" + name + ".svg"
    if doc.preview and not doc.has(key):
        return ""
    raw = doc.read(key)
    root = ET.fromstring(raw)
    alt = "　".join(x.text or "" for x in list(root)[:2])
    return (
        f'<figure class="study-figure" tabindex="0" aria-label="{escape(alt)}">'
        f'<img src="{encoded(raw, "image/svg+xml")}" alt="{escape(alt)}" loading="lazy"></figure>'
    )


def paragraph(s, cls=""):
    return f'<p class="{cls}">{escape(s)}</p>'


def details(name, contents):
    return "<details><summary>" + escape(name) + "</summary>" + contents + "</details>"


def title(s):
    return "<h2>" + escape(s) + "</h2>"


def panel(rows):
    return (
        '<div class="what">'
        + "".join("<p><b>" + escape(k) + "</b>　" + escape(v) + "</p>" for k, v in rows)
        + "</div>"
    )


def home(doc, pdf):
    m = doc.recommend
    change = float(m["AP"]) - doc.original
    intro = f"YOLO 找到人後，MambaPose 逐人預測 17 個關節。固定 COCO val2017 全部 5,000 張，原始系統的串接 Pose AP 為 {doc.original:.3f}。"
    panels = [
        ("平衡版 Pose AP", decimal(m["AP"]), f"與原版相差 {signed(change)} 點"),
        (
            "兩份權重",
            f"{int(m['bytes']) / 1e6:.3f} MB",
            f"比雙 W8 小 {100 * (1 - int(m['bytes']) / doc.dual):.2f}%",
        ),
        ("指定差值查表", "145,443 B", "減少 66,975 B，省 31.53%"),
    ]
    downloads = [
        download("論文摘要與圖表 PDF", "summary.pdf", pdf, "application/pdf"),
        download(
            "實驗工作簿 Excel",
            "study.xlsx",
            doc.read("study.xlsx"),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
        download(
            "完整驗證資料 ZIP", "study.zip", doc.archive.read_bytes(), "application/zip"
        ),
    ]
    chunks = [
        paragraph(intro, "lead"),
        '<div class="cards">'
        + "".join(
            f'<div class="card">{n}<b>{v}</b><small>{t}</small></div>'
            for n, v, t in panels
        )
        + "</div>",
        '<div class="topics">'
        + '<a href="#yolo"><b>01　YOLO</b>比較權重與步階訓練，追查人框和球類的變化。</a>'
        + '<a href="#mamba"><b>02　MambaPose</b>分開看格寬、座標監督與遮擋關節。</a>'
        + '<a href="#system"><b>03　兩者串接</b>選兩個模型，查 AP 差、區間與實際容量。</a></div>',
        '<div class="downloads">' + "".join(downloads) + "</div>",
    ]
    if not doc.preview:
        chunks.append(
            paragraph(
                f"{len(doc.runs)} 筆 COCO 評分含 {len(doc.int_trials)} 筆整數串接、2 筆固定原版人框與 1 筆原版。另有 22 筆 OCHuman 評分，分開判讀。資料包含 75 次正式 QAT 的訓練摘要、圖表與重抽資料。",
                "note",
            )
        )
    chunks.extend(
        [
            title("精度與容量一起看"),
            paragraph(doc.ranking()),
            paragraph(doc.peak(), "note"),
            wrap_table(
                [
                    "配置",
                    "YOLO",
                    "MambaPose",
                    "次數",
                    "Pose AP",
                    "差原版",
                    "權重 MB",
                    "較雙 W8 省",
                ],
                doc.examples(),
                focus=2,
            ),
            paragraph(
                "採三次訓練時先平均各次 AP 和容量。MB 用十進位表示。表內只計兩份封裝，查表容量另計。",
                "note",
            ),
            image(doc, C, "frontier"),
            panel(
                [
                    (
                        "部署基準",
                        "平衡版沿用 YOLO 7/4/7/7、MambaPose 6/4/6/7，另採 INT16 基準與 INT8 差值。研究候選沒有取代這份設定。",
                    ),
                    ("判讀原則", doc.summary_line()),
                ]
            ),
            '<p>延伸閱讀　<a href="#lut">查表圖解</a>　<a href="#thesis">論文與創新</a>　<a href="#queue">驗證紀錄</a></p>',
        ]
    )
    return "".join(chunks)


def yolo(doc):
    out = [
        paragraph(
            "骨幹、融合、人框、球類共四區。這輪從相同 LSQ4 權重開始，只訓練融合區的 42 個矩陣，整個偵測器維持 6/4/6/6。每次重跑偵測與裁切後，串接固定的 6/4/6/7 MambaPose。",
            "lead",
        )
    ]
    if not doc.preview:
        out.extend(
            [
                paragraph(doc.yolo_message(), "call"),
                image(doc, Y, "fusion"),
                image(doc, Y, "primary"),
                title("人框 AP 能解釋串接結果嗎？"),
                paragraph(
                    "同樣的人框 AP 可能包含不同位置、分數和人物。先把框配到有關節標註的人，再將達標變化拆成新增或流失的人，以及兩組都找到的人。"
                ),
                image(doc, Y, "coverage"),
                details(
                    "將正式 AP 拆成寬鬆和嚴格的五個門檻", image(doc, Y, "oks-bands")
                ),
                details(
                    "若把姿態達標門檻由 0.50 提高到 0.95",
                    image(doc, Y, "thresholds")
                    + paragraph(doc.threshold_message())
                    + paragraph(
                        "看過兩個種子在 0.75 的結果後，才增加這項敏感度檢查。同一批人會接受所有門檻的檢查，不能把各欄看成獨立的重複實驗。",
                        "note",
                    ),
                ),
                image(doc, Y, "sport"),
            ]
        )
    out.extend(
        [
            title("訓練有哪些控制？"),
            panel(
                [
                    (
                        "只學步階",
                        "影子權重保持不動，學習一組權重共用的量化步階。步階變動仍可能改變最終整數碼。",
                    ),
                    ("只學權重", "保持步階，在固定格子間調整權重選擇的整數碼。"),
                    ("聯合訓練", "同時更新權重和步階，每次前向都用可封裝的整數倍率。"),
                    (
                        "人物加權",
                        "讓教師認為較可能有人的位置得到較高的學習權重。移位對照保留權重分布，將空間位置平移半個高與寬。",
                    ),
                ]
            ),
            paragraph(
                "三個種子各做 4 輪、404 步，使用相同的 192 張擬合圖和 64 張檢核圖。短測依特徵誤差挑選一次學習率。最後一輪直接評分。"
            ),
            image(doc, Y, "fusion-fit"),
            title("固定影子權重時，實際值也會變嗎？"),
            paragraph(
                "會。步階改變後，原權重除以新步階再取整，可能換到另一個碼。即使碼沒換，乘回新的步階，實際值也可能不同。只學步階時，三次合計有 5.88% 的位置換碼，53.80% 的位置改變實際值。"
            ),
            image(doc, Y, "transitions"),
            paragraph(
                "這項事後診斷以 W8 權重作參考。49% 為格內初始化的上限。各欄顯示訓練前後的變化，未計算每一步的換碼次數。",
                "note",
            ),
            title("修正校正資料中的人物位置"),
            paragraph(
                "舊讀法將人物多邊形前兩個點當成中心和長寬。新讀法取所有頂點的外接框。5,000 張正式評分使用獨立的標註，舊分數仍可描述舊權重。"
            ),
            image(doc, Y, "labels"),
            paragraph(
                "融合區的 15 組新訓練都取教師輸出，沿用同一個舊版 T6 人框頭。下列重校正另外產生平衡版與精簡版權重，不能當成已把這 15 組逐一重訓。",
                "note",
            ),
        ]
    )
    if not doc.preview:
        out.extend(
            [
                wrap_table(
                    ["對照", "指標", "修正前", "修正後", "差值", "98.75% 區間"],
                    doc.calibration_rows(),
                    left=True,
                ),
                image(doc, Y, "recalibration"),
                paragraph(
                    "相同的 128 張檢核圖中，8 個區域與方法組合的人物範圍重建誤差都下降，但 4 個人框和姿態 AP 差值的配對區間都涵蓋零。未來校正使用正確標註，歷史分數繼續綁定原權重。",
                    "call",
                ),
                details("逐層重建誤差與權重改變", image(doc, Y, "local")),
            ]
        )
    return "".join(out)


def mamba(doc):
    out = [
        paragraph(
            "骨幹、SS2D、Transformer 與讀出分四區。這輪讓前三區都用 4 位元，讀出層固定 W8。每次重用精簡版 YOLO 的同一批 10,750 個人框。",
            "lead",
        ),
    ]
    if not doc.preview:
        out.extend(
            [
                paragraph(doc.mamba_message(), "call"),
                image(doc, M, "grid"),
                image(doc, M, "primary"),
            ]
        )
    out.extend(
        [
            title("同樣是 4 位元，為何要調整更新幅度？"),
            paragraph(
                "每個權重可選 16 個值。靠近零的格子密，兩端較疏。局部格寬依每個權重左右相鄰的距離決定更新幅度，推論仍使用同一張碼表。"
            ),
            image(doc, M, "grid-spacing"),
            panel(
                [
                    ("等距起點", "只學步階、只學權重、聯合訓練，共 3 組。"),
                    (
                        "非等距起點",
                        "比較固定整數碼、每個矩陣一個平均格寬、SS2D 或 Transformer 單區改變、兩區一起改變以及格寬錯位，共 6 組。",
                    ),
                    (
                        "機制檢驗",
                        "錯位組保留整體格寬分布，打亂與權重的配對。若對準位置有用，正確配對應該更準。",
                    ),
                ]
            ),
            paragraph(
                "53 個矩陣一起更新，每次訓練 8 輪、392 步。每個起點各用三組 48 步短測選擇學習率，不依正式 AP 選模型。"
            ),
        ]
    )
    if not doc.preview:
        out.extend(
            [
                image(doc, M, "factorial"),
                details(
                    "正式 AP 的增益出現在寬鬆還是嚴格的門檻？",
                    image(doc, M, "oks-bands"),
                ),
                details(
                    "保持相同的人框，在不同定位要求下比較達標人數",
                    image(doc, M, "thresholds")
                    + paragraph(
                        "每種方法都與自己的起點比較。使用姿態去重前的結果，按同一批標註逐人計數。整體 AP 另含排序、去重與誤報的影響。",
                        "note",
                    ),
                ),
                details("實際改變的整數碼和倍率比例", image(doc, M, "updates")),
                details(
                    "換碼是否集中在原先接近分界的權重？",
                    image(doc, M, "transitions")
                    + paragraph(
                        "以 W8 參考值定位初始格內位置。這是事後的機制診斷，權重大小、層別及輸入尺度也可能影響結果。",
                        "note",
                    ),
                ),
                title("在遮擋更多的影像上檢查座標監督"),
                paragraph(
                    "這是前一階段 3/3/3/8 模型的外部驗證，沿用向量和人體尺度監督的三個種子。資料來自本機 OCHuman 測試鏡像，未用於本輪訓練及選擇門檻。"
                ),
                paragraph(doc.external_message(), "call"),
                image(doc, M, "ochuman"),
                image(doc, M, "occlusion"),
                details(
                    "遮擋組有更多難定位的關節嗎？改比同一人的左右兩側",
                    paragraph(
                        "將同一人的左腕配右腕，其他部位也一樣。只取一側可見、另一側標註為遮擋的配對。這項探索可排除兩邊的人物和部位組成不同，但左右動作與標註難度仍可能有差別。"
                    )
                    + image(doc, M, "paired-sides"),
                ),
            ]
        )
    return "".join(out)


def both(doc):
    intro = f"共 {len(doc.runs)} 筆 COCO 評分，合併同一設定的三個種子後有 {len(doc.families)} 組。從平均結果切換到逐次比較，可以任選兩次評分。"
    parts = [paragraph(intro, "lead"), doc.explore()]
    if not doc.preview:
        parts.extend(
            [
                details("原本的 4 位元方法與兩種模型的分數", image(doc, C, "methods")),
                title("18 至 19 MB，先壓哪個模型？"),
                paragraph(
                    "以精簡版作為出發點。第一條路把 YOLO 四區降為 4 位元，保留 MambaPose 6/4/6/7。第二條路保留 YOLO 6/4/6/6，改壓 MambaPose 的前三區。下表每一列都是第二條路相對於第一條路的差值。"
                ),
                image(doc, C, "allocation"),
                paragraph(
                    "依實際兩份權重檔篩選，總容量落在同一範圍。兩條路的碼表、訓練及確切大小也不同。先看到第一階段分數才提出這項比較，僅供部署取捨。",
                    "note",
                ),
                title("舊 LSQ4 補訓後，和分布碼表還差多少？"),
                paragraph(
                    "YOLO 只補訓 LSQ4 融合區，以原 T4 為固定對照。MambaPose 將兩種起點都補訓 392 步。對照分布組使用每個矩陣的平均格寬，這樣可將按位置調整格寬的效果另外檢查。"
                ),
                image(doc, C, "starting-points"),
                paragraph(
                    "最後一列比較 M04 原先的分布減等距差值如何改變。負值代表分布組相對於等距組的優勢下降。不同起點也有碼表與訓練比例的差異，無法把變化全部歸因於碼值間距。",
                    "note",
                ),
                title("兩次替換的效果能直接相加嗎？"),
                paragraph(doc.combined_message(), "call"),
                image(doc, C, "pairs"),
                image(doc, C, "interaction"),
                paragraph(
                    "等距研究從兩邊原 LSQ4 起步，學習這兩邊的權重和步階。部署研究從精簡版起步，測試融合區聯合訓練與姿態兩區局部格寬。兩個模型各自訓練，最後才串接。"
                ),
                paragraph(
                    "13 筆新增評分加上 7 筆已有結果，形成 20 個不同配對。交互作用的區間若跨零，兩個單獨效果相加仍有可能，不能宣稱兩者互相增強。",
                    "note",
                ),
            ]
        )
    parts.extend(
        [
            title("容量、精度與實際效能分開判讀"),
            paragraph(
                "權重容量是兩份 QMS 封裝的長度。查表的節省另計。對應評分包含核心檢查、讀檔和資料處理，執行時間不等於模型推論延遲。下方收有前一階段的獨立測速。"
            ),
        ]
    )
    return "".join(parts)


def lookup(doc):
    lesson = Path(__file__).with_name("lookup.html").read_text(encoding="utf-8")
    raw = json.dumps(doc.doc(C, "lookup"), ensure_ascii=False, separators=(",", ":"))
    lesson = lesson.replace("@@SELECTED@@", raw)
    items = [
        paragraph(
            "相近的表值共用一個基準。查詢時讀一個基準，再讀指定位置的差值，相加就能還原原值。每次只用這兩個數，沒有前一筆的相依性。",
            "lead",
        ),
        lesson,
        image(doc, C, "lookup"),
        title("整份查表省多少？"),
        wrap_table(
            ["模型", "原始", "指定方案", "節省", "可選窄欄位"],
            [
                ["YOLO", "102,572 B", "70,837 B", "31,735 B", "67,681 B"],
                ["MambaPose", "109,846 B", "74,606 B", "35,240 B", "74,606 B"],
                ["合計", "212,418 B", "145,443 B", "66,975 B", "142,287 B"],
            ],
            focus=2,
        ),
        paragraph(
            "指定方案節省 31.53%，包含 11 個候選表的標頭。25 張表共 105,143 格，9 張採用差值，16 張保留原值。GPU 重播時 10,639 個人框與 180,863 組關節輸出均一致。"
        ),
        paragraph(
            "既有 ROM 將 8 張 YOLO 固定小表展開成 32 位元整數，共 4,264 B。窄欄位版使用權重檔中的 8 或 16 位元表示，這 8 張表只需 1,108 B。兩者逐值相符。6 組配對電路都沒有少用 BRAM。只看差值版的邏輯 LUT，1 埠少 39 個、2 埠多 1 個、4 埠多 5 個。",
            "note",
        ),
        title("加一個整數加法器划算嗎？"),
        paragraph(
            "記憶體用等效 RAMB36 塊數，邏輯用 LUT 和暫存器件數。兩者不直接相減。Vivado 2025.2 在 XCU50 上以 4 ns 為目標，按輸出逐值比對。"
        ),
        image(doc, C, "fpga"),
        image(doc, C, "ports"),
        details("如果減少查表管線的拍數", image(doc, C, "pipeline")),
        paragraph(
            "資源統計針對查表核心，時序另有時鐘和測試電路。未量測開發板、整機耗電或端到端加速。",
            "note",
        ),
        title("研究候選，讓兩個模型共用相同差值"),
        paragraph(
            "如果兩段表的差值完全一樣，就能只存一份。再允許反向讀取與逐位元反相，兩個模型可用同一段差值各自還原不同的原值。"
        ),
        image(doc, C, "example"),
        image(doc, C, "sharing"),
        paragraph(
            "77 組比較中，16 格一組、跨模型共用且允許兩種翻轉的檔案為 45,382 B，包含目錄、索引與例外。此研究候選保留在實驗資料，指定部署版維持 145,443 B。",
            "call",
        ),
        image(doc, C, "dictionary"),
        title("差值再右移，能多省多少？"),
        paragraph(
            "算術右移 1 位相當於除以 2 後向下取整。只有一整組的 16 個值都能精確重建，才允許共用。每組索引的兩個位元記錄右移量，所以檔案的其他部分不變。"
        ),
        image(doc, C, "shift"),
        paragraph(
            "這是固定候選集合和欄位下的探索性對照。右移概念參考 CompressedLUT。此處測量兩個模型的差值表，未重現先前論文的完整演算法。",
            "note",
        ),
    ]
    if not doc.preview or doc.has(C + "/1227/shift-rtl.csv"):
        items.extend(
            [
                paragraph(doc.shift_tradeoff(), "call"),
                details(
                    "查看 3 種讀取埠配置與 4 種操作的面積和時序",
                    wrap_table(
                        [
                            "埠數",
                            "操作",
                            "BRAM",
                            "LUT",
                            "暫存器",
                            "建立餘裕 ns",
                            "保持餘裕 ns",
                            "4 ns 目標",
                        ],
                        doc.shift_table(),
                        left=True,
                    ),
                ),
            ]
        )
    if not doc.preview or doc.has(C + "/matched.svg"):
        items.extend(
            [
                title("把基準與索引固定放進同一種記憶體"),
                paragraph(
                    "工具可能把基準和索引存到邏輯 LUT 或 BRAM。為了隔開這個影響，讓每一份表的 6,400 組基準和索引都使用 8 塊 RAMB36，檔案與輸入逐一對照。其餘資料仍由工具配置。"
                ),
                image(doc, C, "matched"),
                paragraph(doc.placement()),
                paragraph(doc.shift_tradeoff(True), "call"),
                details(
                    "查看 12 組固定配置的面積和時序",
                    wrap_table(
                        [
                            "埠數",
                            "操作",
                            "BRAM",
                            "LUT",
                            "暫存器",
                            "建立餘裕 ns",
                            "保持餘裕 ns",
                            "4 ns 目標",
                        ],
                        doc.shift_table(True),
                        left=True,
                    ),
                ),
            ]
        )
    return "".join(items)


def thesis(doc):
    items = [
        paragraph(
            "主軸是定位量化誤差的來源。從權重學習與步階分工開始，接著檢查人物位置、局部格寬和遮擋，最後測量串接效果與硬體成本。",
            "lead",
        )
    ]
    if not doc.preview:
        items.extend(
            [
                title("事先指定的 12 項比較"),
                paragraph(doc.summary_line(), "call"),
                wrap_table(
                    ["類別", "前者減後者", "AP 差", "區間", "下限與上限", "判讀"],
                    doc.primary_table(),
                    left=True,
                ),
                paragraph(
                    "每次重抽整張影像，重新計算 AP，再平均三個種子的差。各題內以 Bonferroni 分配錯誤率，共 10,000 組配對影像抽樣。OCHuman 只有一個主要比較。",
                    "note",
                ),
            ]
        )
        diag = doc.doc(C, "seed-sensitivity")
        lookup = {(r["family"], r["comparison"]): r for r in doc.rows(C, "contrasts")}
        rows = []
        for v in doc.rows(C, "seed-sensitivity"):
            family, name = v["comparison"].rsplit(".", 1)
            r = lookup[family, name]
            rows.append(
                [
                    doc.new[family, name]["label"],
                    *(signed(r[str(j)]) for j in (1221, 1222, 1223)),
                    signed(v["min_leave_one_out"]),
                    signed(v["max_leave_one_out"]),
                    f"[{signed(v['images_plus_seed_weights_low'])}, {signed(v['images_plus_seed_weights_high'])}]",
                ]
            )
        items.append(
            details(
                "是否只靠某一個種子？",
                paragraph(
                    f"原區間有 {diag['fixed_excludes_zero']} 項排除零。改變三個種子的比重後仍維持同一方向且排除零的有 {diag['remaining_under_sensitivity']} 項。"
                    "刪一欄輪流拿掉一個種子。最後一欄從三個配對等機率抽三次，列舉全部 27 種順序，與相同的影像重抽配對。這是事後的描述性檢查，沒有增加訓練次數。"
                )
                + wrap_table(
                    [
                        "比較",
                        "1221",
                        "1222",
                        "1223",
                        "刪一最小",
                        "刪一最大",
                        "比重敏感度範圍",
                    ],
                    rows,
                ),
            )
        )
    items.extend(
        [
            title("研究貢獻與範圍"),
            panel(
                [
                    (
                        "YOLO",
                        "同一個 4 位元融合區，控制可訓練的權重與步階，再將教師人物加權和空間移位配對。用人框、姿態和球類三種結果檢查收益。",
                    ),
                    (
                        "MambaPose",
                        "固定推論碼表，只依量化間距改變訓練時的更新幅度。SS2D 和 Transformer 各自開關，再和格寬錯位比較。",
                    ),
                    (
                        "兩者串接",
                        "在兩種起點分別比較只換偵測、只換姿態與一起替換。分離量化欄位、推論核心和硬體容量的證據。",
                    ),
                    (
                        "查表",
                        "指定版使用分塊差值。另測試可反向、可反相的跨模型共用，將原值、無翻轉、只在同一模型共用列為控制。",
                    ),
                ]
            ),
            paragraph(
                "主比較於相應新串接分數出現前在專案內固定。逐人涵蓋、校正補測、種子比重、所有兩兩比較與共用查表是後續分析。沒有在外部平台預先註冊，也未證明學術首創。",
                "note",
            ),
            title("與已有研究的關係"),
            '<p class="cite">步階梯度參考 <a href="https://arxiv.org/abs/1902.08153">LSQ</a>，人物位置加權可對照 <a href="https://arxiv.org/abs/2111.11837">FGD</a>。本研究固定原本的整數碼表，與<a href="https://openaccess.thecvf.com/content/ACCV2024/papers/Gongyo_Learning_Non-Uniform_Step_Sizes_for_Neural_Network_Quantization_ACCV_2024_paper.pdf">直接學習非等距步階</a>的設定不同。視覺狀態空間的相關方法見 <a href="https://arxiv.org/abs/2501.13624">QMamba</a> 與 <a href="https://arxiv.org/abs/2412.20386">PTQ4VM</a>。表格共用的既有研究見 <a href="https://par.nsf.gov/servlets/purl/10533915">CompressedLUT</a>。</p>',
        ]
    )
    return "".join(items)


def queue(doc):
    done = doc.status["counts"]["done"]
    title_ = "後續實驗完成" if not doc.preview else "研究進度"
    parts = [
        paragraph(
            "三類實驗依序驗證。每一步各有一份輸出摘要，未寫完的工作不列入已完成數。",
            "lead",
        ),
        f'<div class="row"><b>{title_}</b><b>{done} / {doc.status["total"]}</b></div>',
        f'<div class="progress"><span style="width:{100 * done / doc.status["total"]:.2f}%"></span></div>',
        wrap_table(["實驗", "完成", "總數"], doc.stage_counts()),
        paragraph(
            "主要研究安排 215 步，其中 42 次是正式訓練。其他步驟包括短測、封裝、裁切與評分。校正修正的 14 步分開統計。"
        ),
    ]
    if not doc.preview:
        checks = doc.checks
        kernel = doc.doc(C, "kernels")
        models = doc.rows(C, "integer-models")
        n = sum(kernel["unique_by_domain"].values())
        replay = doc.rows(C, "replay")
        joints = sum(int(r["joints_from_integer"]) for r in replay)
        events = doc.rows(C, "attempts")
        incomplete = sum(r["last_for_task"] != "True" for r in events)
        parts.extend(
            [
                title("從封裝到評分"),
                panel(
                    [
                        (
                            "訓練",
                            f"第一階段 33 次，後續 YOLO 15 次、MambaPose 27 次，合計 {checks['training_rows']} 次正式訓練。",
                        ),
                        (
                            "評分",
                            f"第一階段 124 筆，加上 55 筆與校正補測 2 筆，共 {len(doc.runs)} 筆 COCO。另有 22 筆 OCHuman。",
                        ),
                        (
                            "重算",
                            f"共核對 {len(replay)} 筆評分。原系統沿用原始預測，其餘由整數輸出另行解碼 {joints:,} 組關節，重跑去重與評分。各次的逐圖配對與分數全部相符。此項驗證沒有重新訓練或重跑 GPU 前向。",
                        ),
                        (
                            "模型",
                            f"解碼 {len(models)} 份不同的權重封裝。整數串接中有 {doc.comp['distinct_qms_pairs']} 種不同的權重配對。共用相同檔案的組合仍保留原來的評分紀錄。",
                        ),
                        (
                            "推論",
                            f"逐一檢查 {n:,} 個不同的自訂 Triton 核心。未發現浮點指令。範圍不包含未展開的供應商函式、訓練、影像處理或評分。",
                        ),
                        (
                            "查表",
                            f"後續 44 份新封裝中有 {checks['same_table_bindings']} 份和原有查表的內容及位置相同。",
                        ),
                        (
                            "重試",
                            f"共保留 {incomplete} 次重試前的程序紀錄。外部結束訊號只記到最後一次實際觀測，耗時欄以最後成功嘗試為準。",
                        ),
                    ]
                ),
                details(
                    "215 步工作與 14 步校正補測",
                    wrap_table(
                        ["編號", "任務", "狀態", "秒數", "嘗試次數"],
                        [
                            [
                                r["id"],
                                r["task"],
                                "完成",
                                r["seconds"],
                                r["attempts"] or "—",
                            ]
                            for r in doc.rows(C, "jobs")
                        ],
                        left=True,
                    )
                    + wrap_table(
                        ["補測編號", "動作", "輸入", "狀態"],
                        [
                            [i, r["action"], r["input"], "完成"]
                            for i, r in enumerate(doc.rows(C, "calibration-jobs"), 1)
                        ],
                        left=True,
                    ),
                ),
                paragraph(
                    "在專案根目錄執行 python3 quantize.py verify 可離線核對工作簿、摘要與資料包，並從公開的配對差值重算主要區間。執行 python3 quantize.py status 可查本機狀態。"
                ),
            ]
        )
    return "".join(parts)


def generate(doc, source, pdf):
    dom = BeautifulSoup(Path(source).read_text(encoding="utf-8"), "html.parser")
    old = dom.select_one("#study-style")
    if old:
        old.decompose()
    style = dom.new_tag("style", id="study-style")
    style.string = CSS
    dom.head.append(style)
    dom.title.string = "YOLO × MambaPose｜整數量化實驗與比較"
    dom.body.attrs["data-paper"] = "1227"
    dom.select_one("article header span").string = (
        doc.stamp.strftime("%Y-%m-%d %H:%M") + "　台北時間"
    )
    dom.select_one('nav a[href="#queue"]').contents[-1].replace_with("實驗紀錄")
    out = {
        "home": home(doc, pdf),
        "yolo": yolo(doc),
        "mamba": mamba(doc),
        "system": both(doc),
        "lut": lookup(doc),
        "thesis": thesis(doc),
        "queue": queue(doc),
    }
    if len(dom.select("#records tbody tr")) != 68 or len(dom.select("section")) != 7:
        raise ValueError("Unexpected earlier report")
    for j, (key, (category, headline, prior)) in enumerate(CHAPTERS.items()):
        tab = dom.select_one("section#" + key)
        legacy = None
        if prior:
            previous = tab.select_one("#earlier-" + key)
            if previous is not None:
                legacy = previous.extract()
            else:
                legacy = dom.new_tag(
                    "details", id="earlier-" + key, attrs={"class": "earlier"}
                )
                mark = dom.new_tag("summary")
                mark.string = "第一階段紀錄　·　" + prior
                legacy.append(mark)
                note = dom.new_tag("p", attrs={"class": "note"})
                note.string = "下列文字、實驗數目、建議及限制反映當時的研究進度。完整比較請以本頁上方和總覽為準。"
                legacy.append(note)
                for tag in list(tab.find_all(recursive=False)):
                    if tag.name == "h1" or "kicker" in tag.get("class", []):
                        continue
                    legacy.append(tag.extract())
        tab.clear()
        head = f'<div class="kicker">{j:02d}　/　{category}</div><h1>{headline}</h1>'
        if doc.preview:
            head += paragraph("內部排版預覽，使用已完成的資料。", "preview-only")
        fragment = BeautifulSoup(head + out[key], "html.parser")
        for node in list(fragment.contents):
            tab.append(node.extract())
        if legacy:
            tab.append(legacy)
    if not doc.preview:
        from .guide_web import decorate

        decorate(dom, doc)
    ids = [x["id"] for x in dom.select("[id]")]
    if len(set(ids)) != len(ids):
        raise ValueError(("Duplicate ID", {k for k in ids if ids.count(k) > 1}))
    if len(dom.select("a[download]")) != 3 or len(dom.select(".earlier")) != 6:
        raise ValueError("Missing artifacts or prior experiments")
    for element in dom.select("img"):
        if not element["src"].startswith("data:image/"):
            raise ValueError("External image")
    result = str(dom)
    if "@@DATA@@" in result or "@@SELECTED@@" in result or "/home/" in result:
        raise ValueError("Unresolved marker or local path")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--source", type=Path, default=ROOT / "index.html")
    p.add_argument("--pdf", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = load_report(args)
    if doc.preview:
        pdf = args.preview / "summary.pdf"
        if not pdf.is_file():
            pdf = args.source.parents[2] / "03-Combined/summary.pdf"
        dest = args.preview / "index.html"
    else:
        pdf = args.pdf or PDF
        dest = args.output or WEB
    text = generate(doc, args.source, pdf.read_bytes())
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.html")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(dest)
    print(dest.name, len(doc.runs), "trials", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
