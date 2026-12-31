"""Build one offline guide plus the study's measurement and evidence files."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import charts, evidence, tables
from .article import article
from .catalog import PUBLIC, Y, summary
from .verify import verify


def html(data, files):
    template = Path(__file__).with_name("explorer.html").read_text()
    downloads = {}
    names = {
        "steps": "入選步驟",
        "candidates": "全部候選",
        "two-bit": "兩位元",
        "weights": "權重分布",
        "activations": "特徵儲存",
        "duplicates": "去重比較",
        "pipeline": "串接",
        "comparisons": "配對區間",
        "budget": "容量與開發損失",
        "operating": "正式成績取捨",
        "prior-qat": "先前融合區訓練",
    }
    for name, blob in files.items():
        path = Path(name)
        if path.suffix == ".svg":
            key = path.stem.removeprefix("stepwise-")
            if key == "pose":
                key = "effects"
            template = template.replace("@@" + key + "@@", blob.decode())
        if path.suffix == ".csv":
            downloads[names[path.stem]] = blob.decode()
    payload = (
        evidence.encoded(dict(data, downloads=downloads))
        .decode()
        .replace("<", "\\u003c")
    )
    text = template.replace("@@DATA@@", payload)
    if "@@" in text or len(downloads) != len(names):
        raise ValueError("Incomplete reader")
    return text.encode()


def main():
    d = summary()
    files = charts.files(d) | tables.files(d)
    files[Y + "/stepwise.html"] = html(d, files)
    files[Y + "/stepwise.md"] = article(d).encode()
    files[evidence.ZIP] = evidence.archive(d)
    with TemporaryDirectory(dir=PUBLIC / ".work") as temp:
        local = Path(temp)
        code = Y + "/code/07-stepwise"
        shutil.copytree(PUBLIC / code, local / code)
        evidence.publish(local, files)
        verify(local)
        for p in local.rglob("*"):
            if not p.is_file() or code in str(p.relative_to(local)):
                continue
            path = PUBLIC / p.relative_to(local)
            path.parent.mkdir(parents=True, exist_ok=True)
            p.replace(path)
    print("已建立逐區報告與明細", len(files), "份。")


if __name__ == "__main__":
    main()
