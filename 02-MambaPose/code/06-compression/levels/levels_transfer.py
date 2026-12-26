"""Transfer evaluation for the levels study on matched images."""

from .fixed_pair_transfer import FixedPairTransfer
from .levels_data import ROOT, labels
from .levels_package import NAME
from .levels_paired import pairs
from .levels_study import verify

evaluation = FixedPairTransfer(NAME, ROOT, labels, pairs, verify)
collect = evaluation.collect
cases = evaluation.cases
study_config = evaluation.study_config

if __name__ == "__main__":
    evaluation.main()
