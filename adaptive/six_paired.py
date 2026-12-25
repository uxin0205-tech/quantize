"""All distinct nominated policies and each weight control share an image bootstrap."""

import argparse
from itertools import combinations

from .paired_tables import PairedStudy
from .six_select import CONTROLS, ROOT, labels, source
from .six_study import verify


def pairs():
    models = labels()
    ids = {**models, **CONTROLS}
    rows = list(combinations(models, 2))
    rows.extend((m, ctrl) for m in models for ctrl in CONTROLS)
    return {f"{a}_minus_{b}": (ids[a], ids[b]) for a, b in rows}


experiment = PairedStudy(ROOT, source, verify, pairs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", action="store_true")
    experiment.main(parser.parse_args().ready)
