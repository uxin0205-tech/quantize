"""Inventory the two pinned release graphs without saving any model tensors."""

import argparse
import inspect
import json

import torch

from archive import HERE, model, setup_env
from pack_model import collect, fold_norms


def source(fn):
    try:
        return [inspect.getsourcefile(fn), inspect.getsourcelines(fn)[1]]
    except (TypeError, OSError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag", choices=("s16", "m04"))
    args = ap.parse_args()
    setup_env(args.tag)
    net = model(args.tag)
    if args.tag == "s16":
        fold_norms(net)
    classes, nodes = {}, []
    for name, mod in net.named_modules():
        label = type(mod).__qualname__
        code = source(mod.forward)
        classes.setdefault(label, [])
        if code and code not in classes[label]:
            classes[label].append(code)
        fields = {
            key: val
            for key, val in vars(mod).items()
            if isinstance(val, (int, float, bool, str, type(None)))
            and not key.startswith("_")
            and key != "training"
        }
        nodes.append({"name": name, "op": label, "attrs": fields})
    extra = {}
    seen = {id(t) for _, _, t in collect(net, args.tag)}
    nested = {}

    def track(path, obj):
        if isinstance(obj, torch.Tensor) and id(obj) not in seen:
            nested[path] = [str(obj.dtype), list(obj.shape)]
        if isinstance(obj, (list, dict, tuple)) and id(obj) not in seen:
            seen.add(id(obj))
            for k, v in obj.items() if isinstance(obj, dict) else enumerate(obj):
                track(f"{path}.{k}", v)

    for name, mod in net.named_modules():
        for attr, v in vars(mod).items():
            track(f"{name}.{attr}", v)
    if args.tag == "m04":
        m = net.model
        for obj in (m, m.base.backbone.layers[1].blocks[0].op):
            for n in dir(obj):
                if (
                    n.startswith("_")
                    or not callable(getattr(obj, n))
                    or n in dir(__import__("torch").nn.Module)
                ):
                    continue
                data = source(getattr(obj, n))
                if data:
                    extra[type(obj).__name__ + "." + n] = data
    (HERE / "runs" / args.tag / "graph.json").write_text(
        json.dumps(
            {"classes": classes, "nodes": nodes, "extra": extra, "nested": nested},
            indent=2,
        )
    )
    print("Extra buffers", len(nested), list(nested)[:8])
    print(args.tag, len(nodes), len(classes))


if __name__ == "__main__":
    main()
