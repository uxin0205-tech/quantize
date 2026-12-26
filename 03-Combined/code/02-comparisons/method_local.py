"""Class score versus box regression, with all four widths and alphabets fixed."""

from .method_sweep import YCOMPACT, Y, bank_for, change
from .protocol import BASE, RUN, check, read, write


def run():
    import torch

    from archive import setup_env

    from .s16_study import score

    setup_env("s16")
    torch.manual_seed(1221)
    original = read(Y / "fit.json")
    bank = bank_for("s16", [BASE, YCOMPACT])
    base = bank.components(YCOMPACT)
    methods = {}
    for mode in ("equal", "gate", "rolled"):
        parent = original["methods"][mode]
        trial = bank.components(parent)
        for part, branch in [("box", "cv2"), ("cls", "cv3")]:
            label = "az" + mode + part
            mods = {
                bank.names[
                    f"graph.model.23.detect_head.one2one_{branch}.{j}.2.{suffix}"
                ]
                for j in range(3)
                for suffix in ("weight", "bias")
            }
            values = {
                k: (trial if k in mods else base)[k]
                for k, zone in bank.owners.items()
                if zone == "detect"
            }
            if len(mods) != 6 or not mods.issubset(values):
                raise ValueError(part)
            args = {
                "base": YCOMPACT,
                "parent": parent,
                "bank": bank.info(parent.split("_")[2])["sha256"],
                "updated": sorted(mods),
            }
            if not (bank.store / label).is_dir():
                bank.save(label, 6, values, args, {}, regions=["detect"])
            if bank.info(label)["recipe"] != args:
                raise ValueError("Changed branch")
            methods[mode + "-" + part] = change(YCOMPACT, 2, label)
    pairs = [
        score(list(methods.values()), mirror, bank=bank) for mirror in (False, True)
    ]
    ap = {k: [v[k]["metrics"]["person_AP"] for v in pairs] for k in methods.values()}
    ap.update(original["AP"])
    order = sorted(ap, key=lambda k: (-min(ap[k]), -sum(ap[k]), k != YCOMPACT, k))
    write(
        Y / "local.json",
        {"methods": methods, "AP": ap, "order": order, "chosen": order[0]},
    )
    print(order, ap, flush=True)


if __name__ == "__main__":
    write(RUN / "source.json", check())
    run()
