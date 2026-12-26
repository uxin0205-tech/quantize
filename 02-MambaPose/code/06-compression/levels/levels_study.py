"""Verify the original four regional rules before scoring all six table variants."""

from . import levels_data
from .audit import Reference
from .fixed_pair_study import FixedPairStudy
from .levels_data import LevelsBank
from .levels_tune import validate
from .twin_codec import TWIN
from .two_codec import TWO


class ConditionalReference(Reference):
    def arrays(self, policy):
        for method in set(policy.values()) - {"w8"}:
            spec = self.bank.info(method)
            self.bank.check(
                method, self.bank.data(method), spec["regions"], spec["regional_rule"]
            )
        return super().arrays(policy)

    def expected_codec(self, method, zone, fields):
        if method == "w8":
            return super().expected_codec(method, zone, fields)
        if (
            zone not in self.bank.info(method)["regions"]
            or len(fields["alphabet"]) != 16
        ):
            raise ValueError("Incorrect alphabet")
        code = int(fields["codec"].item())
        if code not in (TWIN, TWO):
            raise ValueError("Unexpected encoder")
        return code


study = FixedPairStudy(
    levels_data,
    LevelsBank,
    ConditionalReference,
    validate,
    "features",
    "levels-v1",
    1900,
    38681,
)
records = study.records
verify = study.verify

if __name__ == "__main__":
    study.main()
