"""Repeat the vector-based QA0V multiplier training with fixed two-bit selectors."""

import torch

from .m04_data import fit_crops, prepare, receipt
from .m04_local import teacher
from .m04_qat import optimize
from .two_data import ROOT, TwoBank, decoding, initial, trained, tuning
from .two_study import calibration


def main():
    calibration()
    if (ROOT / "finalists.json").exists():
        raise ValueError("Tuning closed")
    prepare()
    bank = TwoBank()
    samples, info = fit_crops(2048, 1221, True)
    ref = teacher(bank, samples)
    pixels = torch.cat(samples).cuda()
    fixed = {}
    with decoding():
        for prefix, label in tuning().items():
            student = initial()[label]
            k = optimize(bank, student, prefix, "v", 8, pixels, ref, info, 32)
            if k != trained(prefix):
                raise ValueError("Unexpected new model")
            fixed[label] = k
    receipt(ROOT / "tuned.json", fixed)


if __name__ == "__main__":
    main()
