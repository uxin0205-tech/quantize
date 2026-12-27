"""Print the illustrated primer from the public repository, no GPU or local runs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .book import Report
from .guide import PROJECT
from .guide_sheets import training
from .overview import Study
from .share import C


class Reader(Study):
    """Read only completed chapter tables from a public checkout, without the full archive."""

    preview = False

    def __init__(self, project):
        self.project = project
        changed = max(
            p.stat().st_mtime
            for p in [project / "README.md", *project.glob("0*/README.md")]
        )
        self.stamp = datetime.fromtimestamp(changed, timezone.utc)
        self.contrasts = {
            (r["family"], r["comparison"]): r for r in self.rows(C, "contrasts")
        }
        self.new = {k: v for k, v in self.contrasts.items() if v["primary"] == "True"}
        self.supplements = {"fusion", "repair", "ochuman"}
        if sum(r["AP"] is not None for r in training(project)) == 27:
            if sum(family == "mamba" for family, _ in self.new) != 5:
                raise ValueError(
                    "Check the five prespecified pose contrasts before publishing"
                )
            self.supplements.update(("grid", "cell"))

    def read(self, key):
        area, *path = key.split("/")
        if len(path) == 2 and path[0] == "1227":
            directory = self.project / area / "data"
            if area == C:
                directory = directory / "1227"
            return (directory / path[1]).read_bytes()
        (name,) = path
        return (self.project / area / "figures" / name).read_bytes()


def make(dest, project=PROJECT):
    dest.parent.mkdir(exist_ok=True, parents=True)
    Report(Reader(project), dest, primer=project).make()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--project", type=Path, default=PROJECT)
    args = p.parse_args()
    make(args.dest, args.project)
