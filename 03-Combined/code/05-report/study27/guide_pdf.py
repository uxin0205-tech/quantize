"""Print the illustrated primer from the public repository, no GPU or local runs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .book import Report
from .guide import PROJECT


class Reader:
    preview = False

    def __init__(self, project):
        self.project = project
        changed = max(
            p.stat().st_mtime
            for p in [project / "README.md", *project.glob("0*/README.md")]
        )
        self.stamp = datetime.fromtimestamp(changed, timezone.utc)

    def read(self, key):
        area, name = key.split("/")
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
