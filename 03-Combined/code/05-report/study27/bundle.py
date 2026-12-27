"""Assemble and check a standalone local copy without modifying the public project."""

import argparse
import ast
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup

from final06.protocol import ROOT, read, sha, write

from .control import OUT
from .guide import FULL_PAGES, ORDER
from .share import SHARE, C, M, Y
from .summary import DOCUMENTS

PROJECT = ROOT.parents[1]
PAGES = ("README.md", M + "/README.md", C + "/README.md")
REPORT = ("index.html", C + "/summary.pdf", C + "/data/study.zip", C + "/study.xlsx")
BLOCKED = (b"/home/", b"hplab", b"BEGIN PRIVATE KEY", b"github_pat_", b"ghp_")


def generated(key):
    if key in REPORT or key in PAGES:
        return True
    path = Path(key)
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 3:
        return False
    if path.parts[0] not in (Y, M, C):
        return False
    if not re.fullmatch("[a-zA-Z0-9_.-]+", path.name):
        return False
    if path.parts[1] == "figures":
        return len(path.parts) == 3 and path.suffix in (".svg", ".png")
    return (
        path.parts[1] == "data"
        and path.suffix in (".csv", ".json")
        and (
            len(path.parts) == 3
            or (len(path.parts) == 4 and path.parts[:3] == (C, "data", "1227"))
        )
    )


def files():
    for k in PAGES:
        yield k, DOCUMENTS / k
    for path in sorted(SHARE.rglob("*")):
        if path.is_file():
            yield path.relative_to(SHARE).as_posix(), path


def inspect(site, final):
    for f in site.rglob("*"):
        if not f.is_file():
            continue
        if f.is_symlink():
            raise ValueError("No symlinks in the report")
        if f.suffix == ".md":
            for s in re.findall(r"\]\(([^)]+)\)", f.read_text(encoding="utf-8")):
                if "://" not in s and not (f.parent / s.split("#")[0]).exists():
                    raise FileNotFoundError((f, s))
        if f.suffix == ".json":
            json.loads(f.read_bytes())
        if f.suffix == ".py":
            ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        if f.suffix == ".svg":
            ET.parse(f)
        if f.suffix == ".csv":
            with f.open(encoding="utf-8-sig", newline="") as fp:
                lines = csv.reader(fp)
                n = len(next(lines))
                if not n or any(len(v) != n for v in lines):
                    raise ValueError(f)
    doc = BeautifulSoup(
        (site / "index.html").read_text(encoding="utf-8"), "html.parser"
    )
    ids = [x["id"] for x in doc.select("[id]")]
    if (
        len(doc.select("section")) != 7
        or len(doc.select("#records tbody tr")) != 68
        or len(ids) != len(set(ids))
        or any(x["href"][1:] not in ids for x in doc.select("a[href^='#']"))
        or any(
            not x.get("src", "").startswith("data:image/") for x in doc.select("img")
        )
    ):
        raise ValueError("Broken local navigation or image")
    if final:
        if (
            len(doc.select("a[download]")) != 3
            or len(doc.select(".earlier")) != 6
            or doc.select(".preview-only")
            or len(doc.select(".guide-lab")) != 2
            or len(doc.select(".lesson")) != len(ORDER)
        ):
            raise ValueError(
                "Expected the three integrated downloads and six historical panels"
            )
        if not read(site / C / "data/1227/status.json")["complete"]:
            raise ValueError("Unfinished queue")
        count = subprocess.check_output(
            ["pdfinfo", site / C / "summary.pdf"],
            env={**os.environ, "LC_ALL": "C"},
            text=True,
        )
        if not re.search(rf"(?m)^Pages:\s+{FULL_PAGES}\s*$", count):
            raise ValueError(f"Expected {FULL_PAGES} pages")
    subprocess.run(
        [sys.executable, "-B", "quantize.py", "verify"], cwd=site, check=True
    )


def tracked(project):
    base = ["git", "-C", str(project)]
    head = subprocess.check_output([*base, "rev-parse", "HEAD"], text=True).strip()
    keys = (
        subprocess.check_output(
            [
                *base,
                "ls-files",
                "-z",
                "--",
                "README.md",
                "index.html",
                "quantize.py",
                Y,
                M,
                C,
            ]
        )
        .decode()
        .split("\x00")
    )
    return head, [k for k in keys if k]


def build(project):
    revision, keys = tracked(project)
    site = Path(mkdtemp(prefix="report-", dir=OUT))
    changes = {}
    for key in keys:
        src = project / key
        if (
            src.is_symlink()
            or not src.is_file()
            or not src.resolve().is_relative_to(project)
        ):
            raise ValueError(("Invalid tracked report source", key))
        (site / key).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, site / key)
    complete = set()
    for key, src in files():
        if (
            not generated(key)
            or src.is_symlink()
            or key in complete
            or not src.resolve().is_relative_to(OUT)
            or src.stat().st_size >= 95_000_000
        ):
            raise ValueError(("Unexpected output", key))
        complete.add(key)
        if src.suffix not in (".xlsx", ".zip", ".pdf", ".png") and any(
            v in src.read_bytes() for v in BLOCKED
        ):
            raise ValueError(("Local text in the public report", key))
        dest = site / key
        prev = sha(dest) if dest.is_file() else None
        if prev != sha(src):
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
            changes[key] = {"before": prev, "after": sha(dest)}
    if not set(REPORT + PAGES) <= complete:
        raise ValueError("Missing report files")
    inspect(site, True)
    write(
        OUT / "publication.json",
        {"revision": revision, "directory": site.name, "files": changes},
        mutable=True,
    )
    print("Verified local copy", site.name, len(changes), "new or updated files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=PROJECT)
    build(p.parse_args().source.resolve())
