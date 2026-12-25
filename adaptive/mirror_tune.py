"""Use the QA0V calibration recipe unchanged for all three new 3-bit control arms."""

import torch

from region_layout import read

from .m04_data import fit_crops, prepare, receipt
from .m04_local import teacher
from .m04_qat import optimize
from .mirror_data import MODES, ROOT, MirrorBank, decoding, identity, key, tuned


def main():
    if (ROOT / "locked.json").exists() or read(ROOT / "fit3.json")[
        "identity"
    ] != identity():
        raise ValueError("Inconsistent mirror experiment")
    prepare()
    bank = MirrorBank()
    crops, info = fit_crops(2048, 1221, True)
    with decoding():
        ref = teacher(bank, crops)
        rgb = torch.cat(crops).cuda()
        decisions = {}
        for m in MODES:
            k = key(m, 3)
            result = optimize(bank, k, "mir" + m, "v", 8, rgb, ref, info, 32)
            if result != tuned(m):
                raise ValueError("Wrong model key")
            decisions[k] = result
            for a, b in zip(
                result.split("_")[:3], tuned("t").split("_")[:3], strict=True
            ):
                first, second = (bank.info(f)["recipe"] for f in (a, b))
                if any(
                    v != second[field]
                    for field, v in first.items()
                    if field not in ("student", "groups", "parent")
                ):
                    raise ValueError("Calibration conditions differ from QA0V")
    receipt(ROOT / "global.json", decisions)


if __name__ == "__main__":
    main()
