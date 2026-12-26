"""Match uncompressed and QMS2 byte budgets for all 14 twin-multiplier models."""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

from region_layout import ROOT as PROJECT
from region_layout import read

from . import stream_fit as codec
from .data import digest, study
from .m04_data import TAG, receipt
from .twin_data import ROOT, labels
from .twin_study import verify


def run(dest):
    verify()
    sources = {label: ROOT / "packed" / key for label, key in labels().items()}
    rows = {}
    for label, source in sources.items():
        directory = ROOT / "stream" / label
        if not (directory / "score.json").exists():
            with patch.multiple(
                codec, sources=lambda tag: sources, study=lambda tag: ROOT
            ):
                codec.analyse(TAG, label, True)
        score = read(directory / "score.json")
        raw = codec.read_model(source)
        blob = (directory / "model.qms").read_bytes()
        if (
            score["source"] != codec.identity(source)
            or score["name"] != label
            or digest(directory / "model.qms") != score["sha256"]
            or len(blob) != score["bytes"]
            or score["original"] != sum(map(len, raw.values()))
            or score["original"]
            != read(ROOT / "dev" / (source.name + ".json"))["model_bytes"]
            or score["rows"][score["choice"]]["total"] != len(blob)
            or min(r["total"] for r in score["rows"].values()) != len(blob)
            or set(score["rows"]) != set(codec.OPTIONS)
            or codec.recover(blob) != raw
            or any(
                digest(Path(__file__).with_name(k + ".py")) != v
                for k, v in score["recipe"].items()
            )
        ):
            raise ValueError(("Different integer weight study", label))
        if (
            label == "qh_x"
            and (study(TAG) / "stream/w2228/model.qms").read_bytes() != blob
        ):
            raise ValueError("Different public qh_x")
        rows[label] = score
    dest.mkdir(parents=True, exist_ok=True)
    receipt(dest / "m04-twin-storage.json", rows)
    with (dest / "m04-twin-storage.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "original_bytes",
                "best",
                "code_bytes",
                "scale_bytes",
                "metadata_bytes",
                "qms_bytes",
                *codec.OPTIONS,
            ]
        )
        for label, score in rows.items():
            current = score["rows"][score["choice"]]
            writer.writerow(
                [
                    label,
                    score["original"],
                    score["choice"],
                    current["code_stream"],
                    current["scale_stream"],
                    current["metadata"],
                    score["bytes"],
                    *(score["rows"][k]["total"] for k in codec.OPTIONS),
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PROJECT / "docs")
    run(p.parse_args().out)
