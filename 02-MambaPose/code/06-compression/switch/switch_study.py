"""Lock every adjacent weight-code policy and run the same fixed-box benchmark."""

from . import switch_data
from .fixed_pair_study import FixedPairStudy
from .switch_data import SwitchBank
from .switch_tune import validate
from .twin_study import TwinReference

study = FixedPairStudy(
    switch_data,
    SwitchBank,
    TwinReference,
    validate,
    "candidates",
    "switch-v1",
    2000,
    40581,
)
records = study.records
verify = study.verify

if __name__ == "__main__":
    study.main()
