"""Publish four standalone chapters, combined PDF, figures, workbook, and offline evidence bundle."""

import base64
import os
import re
import subprocess
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .overview_book import export
from .protocol import ROOT
from .results_summary import PICKS
from .study_audit import DEST, FOLDER
from .study_tables import HERE, TOPICS, make, publish_bytes
from .system_catalog import save_text, write_csv

IDS = ("yolo", "mamba", "system", "innovation")
TITLES = (
    "YOLO 的量化過程",
    "MambaPose 的量化過程",
    "合併討論與部署取捨",
    "創新候選、反例與下一步",
)
LEADS = (
    "固定 M04，17 組偵測設定。T4 在融合區十種方法中取得最高串接 AP，球與球棒則由不同方法領先。",
    "固定精簡版 YOLO，42 組姿態設定。3 位元向量訓練平均提高 1.040 AP，另列早期固定框和低位元探索。",
    "原版 70.941，整數最高 70.735。影片平衡版為 70.663，兩份模型共 22.813 MB，較雙 W8 省 26.74%。",
    "換用 W8 座標比只換格子多改善 0.799 AP。回歸距離加權沒有額外勝過向量訓練的證據，暫不擴到 4 位元。",
)
PRIMARY = ("Y 固定另一側", "M 固定另一側", "系統 完整串接", "驗證 配對差異")
SUPPLEMENTS = (
    {"fusion": "Y 同位元", "targets": "Y 任務取捨", "baseball": "Y 球與球棒"},
    {"methods": "M 同位元", "seeds": "M 三種子訓練", "joints": "M 關節診斷"},
    {"budgets": "系統 容量選型", "frontier": "系統 容量前緣", "models": "系統 模型檔"},
    {
        "controls": "驗證 新方法對照",
        "gains": "驗證 三種子增益",
        "plan": "驗證 同格座標計畫",
        "queue": "紀錄 追加佇列",
    },
)


def html_page(f, parts):
    result = []
    for s in parts:
        if s.startswith("!["):
            title, name = re.fullmatch(r"!\[(.+)\]\((.+)\)", s).groups()
            content = base64.b64encode((f / name).read_bytes()).decode()
            result.append(
                f'<figure><img loading="lazy" alt="{escape(title)}" src="data:image/png;base64,{content}"><figcaption>{escape(title)}</figcaption></figure>'
            )
        elif s.startswith("| "):
            table = []
            for j, line in enumerate(s.splitlines()):
                if j == 1:
                    continue
                tag = "th" if not j else "td"
                table.append(
                    "<tr>"
                    + "".join(
                        f"<{tag}>{escape(item.strip())}</{tag}>"
                        for item in line[1:-1].split("|")
                    )
                    + "</tr>"
                )
            result.append(
                '<div class="wide"><table>' + "".join(table) + "</table></div>"
            )
        else:
            tag = "h3" if s.startswith("### ") else "h2" if s.startswith("## ") else "p"
            result.append(f"<{tag}>" + escape(s.lstrip("# ")) + f"</{tag}>")
    return "<article>" + "".join(result) + "</article>"


def website(path, chapters, table, foot):
    from .results_layout import formatted

    text = Path(__file__).with_name("study.html").read_text()
    values = {
        "CARDS": "".join(
            f'<a href="#{k}">0{i + 1}　{TITLES[i]}<p>{LEADS[i]}</p></a>'
            for i, k in enumerate(IDS)
        ),
        "PAGES": "".join(chapters),
        "FOOT": foot,
    }
    cols = [0, 1, 2, 3, 4, 5, 6, 12, 13, 7, 8, 9, 10, 11, 17]
    values["HEAD"] = "".join("<th>" + table["headers"][k] + "</th>" for k in cols)
    lines = []
    for v in table["rows"]:
        lines.append(
            f'<tr data-id="{escape(v[0])}" data-ap="{v[1]}" data-mb="{v[5] or 0}" data-f1="{v[3]}" '
            f'data-ball="{int(all(v[k] is not None for k in (8, 9, 10)))}">'
            + "".join("<td>" + escape(formatted(v[k])) + "</td>" for k in cols)
            + "</tr>"
        )
    values["ROWS"] = "".join(lines)
    for k, s in values.items():
        text = text.replace("@@" + k + "@@", s)
    save_text(path, text)


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / "mpl"))
    from .study_pages import innovation, mamba, opening, system, yolo

    data, book, notes, group = make()
    t = {k: v["rows"] for k, v in book.items()}
    stamp = data["stamp"]
    picks = PICKS[:-1] + [("3 位元前期對照", "compact-qa_x"), PICKS[-1]]
    sources = t["紀錄 證據索引"]
    with TemporaryDirectory(dir=DEST) as tmp:
        out = Path(tmp)
        export(
            out / "experiments.xlsx",
            data,
            book,
            picks=picks,
            intro=notes,
            caption="第 06 組　/　Y 為 YOLO，M 為 MambaPose。完整串接有 68 組整數與 1 筆原版。容量節省以雙 W8 為基準。點下方名稱進入各表。",
        )
        write_csv(out / "sources.csv", book["紀錄 證據索引"]["headers"], sources)
        chapters = []
        links = []
        front = opening(out, t)
        pdfs = [out / "sheet-front.pdf"]
        front.finish(
            pdfs[0],
            1,
            stamp,
            section="研究全紀錄    /    S16  +  M04",
            footer="第 06 組      /      研究順序與目錄",
        )
        chapters.append(
            "<details><summary>展開研究順序與四輪任務表</summary>"
            + html_page(out, front.md)
            + "</details>"
        )
        count = 1
        for i, gen in enumerate([yolo, mamba, system, innovation]):
            f = out / FOLDER[i]
            f.mkdir()
            part = TOPICS[i]
            section = f"0{i + 1}    /    " + part
            md = [
                f"# {section}",
                LEADS[i],
                "[本篇 PDF](report.pdf) · [主要數據](data.csv) · [全套總覽](../README.md)",
            ]
            html = [
                f'<section id="{IDS[i]}"><div class="topics"><strong>{section}</strong><a href="{f.name}/report.pdf">本篇 PDF</a><a href="{f.name}/data.csv">主要 CSV</a></div>'
            ]
            extras = []
            for stem, name in SUPPLEMENTS[i].items():
                sheet = book[name]
                write_csv(f / (stem + ".csv"), sheet["headers"], sheet["rows"])
                extras.append((stem + ".csv", name.split(" ", 1)[1]))
            md.append(
                "延伸數據　"
                + " · ".join(f"[{title}]({file})" for file, title in extras)
            )
            html.append(
                "<p>延伸數據　"
                + " · ".join(
                    f'<a href="{f.name}/{file}">{title}</a>' for file, title in extras
                )
                + "</p>"
            )
            pieces = []
            for p in gen(f, t, data["runs"]):
                count += 1
                pieces.append(out / f"sheet-{count}.pdf")
                md.append(
                    p.finish(
                        pieces[-1],
                        count,
                        stamp,
                        section="量化實驗     /     " + section,
                        footer="S16  +  M04      /      研究紀錄      /      第 06 組",
                    )
                )
                html.append(html_page(f, p.md))
            chapters.append("".join(html) + "</section>")
            pdfs.append(f / "report.pdf")
            subprocess.run(["pdfunite", *pieces, pdfs[-1]], check=True)
            primary = book[PRIMARY[i]]
            write_csv(f / "data.csv", primary["headers"], primary["rows"])
            md += [
                "## 工作簿對照",
                "[完整工作簿](../experiments.xlsx) · [來源索引](../sources.csv)",
            ]
            for name, tab in book.items():
                if group[name] == i:
                    md.append(f"- **{name}**　{len(tab['rows'])} 筆。{notes[name]}")
            for path in sorted(f.glob("*.svg")):
                md.append(f"[{path.stem} 向量圖]({path.name}) · [PNG]({path.stem}.png)")
            links.append(
                f"| [0{i + 1}　{part}]({f.name}/README.md) | {len(pieces)} | [PDF]({f.name}/report.pdf) · [CSV]({f.name}/data.csv) | {LEADS[i]} |"
            )
            save_text(f / "README.md", "\n\n".join(md) + "\n")
        subprocess.run(["pdfunite", *pdfs, out / "study.pdf"], check=True)
        foot = f"工作簿 {len(book) + 1} 張表，{len(sources)} 份來源。前 6 批共 358 筆工作含沿用。2026-12-25 13:27 更新時，追加的 86 項同格座標工作仍待執行。"
        website(out / "index.html", chapters, book["系統 完整串接"], foot)
        text = [
            "# YOLO 與 MambaPose 整數量化研究全紀錄",
            "[離線查詢頁](index.html) · [完整 PDF](study.pdf) · [Excel 工作簿](experiments.xlsx) · [來源索引](sources.csv) · [報告與證據包](quantization.zip)",
            f"共 {count} 頁，按研究問題分篇。" + foot,
            "| 主題 | 頁數 | 取得資料 | 重點 |",
            "|---|---:|---|---|",
            *links,
            "## 先確認比較條件",
            "1. 開發篩選用標註人框，M04 開發集 1,461 人、確認集 1,654 人。早期正式單模型結果用 104,125 個固定外部框，W8 為 71.927 AP。兩者各自比較。",
            "2. 第 06 組使用 system 6080a77。COCO val2017 共 5,000 張，原版 10,880 個人框的 Pose AP 為 70.941。整數串接用各自 S16 的實際人框。固定精簡版時使用 10,750 個框。",
            "3. 兩張固定另一側的表格都含 compact-w6467。全表按組合 ID 去重，第一至四輪分別新增 20、23、12、13 組，含保留的查表對照。68 組另加一筆原版。早期 302 筆為歷史引用，包含沿用結果。",
            "## 資料和重現",
            "原始工作共 6 批 358 筆，含訓練、包裝、驗證、重抽與沿用。第四輪首次因整數驗證環境變數漏設而中斷，補上 DISABLE_PTXAS_OPT=1 後沿用原倍率與訓練資料。修復後 12 份封裝與 15 份正式評分都已完成。",
            "工作簿依序收錄 YOLO、MambaPose、合併討論、創新驗證及執行紀錄。系統模型檔表列 61 個設定的權重路徑與 SHA256。相同檔案可有不同的查表執行設定。audit.json 提供核對值與新增的事後統計。",
            "解壓縮後開啟 `index.html` 即可離線查詢。ZIP 中的 `evidence/` 按專案相對路徑保留表格、計畫及紀錄。來源索引的 SHA256 對應本機原件，公開 SHA256 對應將家目錄前綴換成 `~/` 的公開檔。從 GitHub 取得整個專案後，在根目錄執行 `python3 -B verify_results.py` 可核對封存檔和各組分數。",
            "重算 AP 和重建報告需要原工作區、上游程式、模型、資料集和重播張量。原始紀錄中的路徑亦以該工作區為準。備齊後依序執行下列指令。",
            '```bash\nCUDA_VISIBLE_DEVICES="" ../mambapose/.venv/bin/python -B -m final06.study_audit\npython3 -B -m final06.study\n```',
        ]
        save_text(
            out / "README.md",
            "\n".join(text[:1])
            + "\n\n"
            + "\n\n".join(text[1:3])
            + "\n\n"
            + "\n".join(text[3:9])
            + "\n\n"
            + "\n\n".join(text[9:])
            + "\n",
        )
        files = [
            p for p in out.rglob("*") if p.is_file() and not p.name.startswith("sheet-")
        ]
        with ZipFile(out / "quantization.zip", "w", compression=ZIP_DEFLATED) as z:
            for path in files:
                z.write(path, path.relative_to(out))
            z.write(DEST / "audit.json", "audit.json")
            for _, _, _, path, _, _ in sources:
                z.writestr("evidence/" + path, publish_bytes(ROOT / path))
        for path in [*files, out / "quantization.zip"]:
            target = DEST / path.relative_to(out)
            target.parent.mkdir(exist_ok=True)
            path.replace(target)
        print(count, "pages", len(book) + 1, "sheets", len(sources), "sources")


if __name__ == "__main__":
    main()
