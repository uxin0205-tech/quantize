"""Transfer evaluation for the switch study on matched images."""

from .fixed_pair_transfer import FixedPairTransfer
from .switch_data import ROOT, labels
from .switch_package import NAME
from .switch_paired import pairs
from .switch_study import verify

evaluation = FixedPairTransfer(NAME, ROOT, labels, pairs, verify)
collect = evaluation.collect
cases = evaluation.cases
study_config = evaluation.study_config

if __name__ == "__main__":
    evaluation.main()
