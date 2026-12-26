"""Run frozen policies and matched controls on full validation data with shared input batches."""

import argparse
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from archive import setup_env
from infer import network
from region_layout import REGIONS, home, read, source, write
from region_search import BASELINE
from score_integer import PersonView, s16


def frozen(tag):
    root = home(tag)
    pick = read(root / "selection.json")
    keys = [v["key"] for v in pick["chosen"].values()] + list(pick["controls"].values())
    return list(dict.fromkeys(keys))


def load(tag, key, study=None):
    root = study or home(tag)
    original = key == BASELINE and study is None
    folder = source(tag) if original else root / "packed" / key
    report = read(root / "dev" / (key + ".json"))
    header = read(folder / "index.json")
    if header["payload_sha256"] != report["payload_sha256"]:
        raise ValueError("Changed payload")
    if study and read(study / "locked.json")["records"][key] != report:
        raise ValueError("Changed frozen experiment")
    if not original:
        fixture = read(folder / "fixture.json")
        if (
            fixture["region_policy"] != report["policy"]
            or fixture["payload_sha256"] != header["payload_sha256"]
        ):
            raise ValueError("Unaudited policy")
    name, model = network(folder)
    if name != tag or model.unused:
        raise ValueError(key)
    return model


def save(tag, key, sub, split, result, tmp, study=None):
    root = study or home(tag)
    folder = root / "formal" / key / sub
    tmp.mkdir(exist_ok=True)
    report = {
        "model": tag,
        "case": root.name + "/packed/" + key
        if key != BASELINE or study
        else source(tag).name,
        "payload_sha256": read(root / "dev" / (key + ".json"))["payload_sha256"],
        "scope": "integer network including output decode",
        "split": split,
        "results": result,
    }
    write(tmp / "scores.json", report)
    folder.parent.mkdir(exist_ok=True, parents=True)
    if folder.exists():
        raise FileExistsError(folder)
    tmp.rename(folder)
    print(key, sub, result.get("scores", result.get("ball_ap", result)), flush=True)


def baseball(keys, root, tmp, study=None):
    from score_models import people

    # Keep the pose outputs in their original INT16 form for source-paired resampling.
    splits = [("bbat", "formal-val"), ("mlb", "test")]
    if study:
        splits.extend([("mlb_val", "val"), ("mlb_A", "A"), ("mlb_B", "B")])
    for key in keys if study else [*keys, BASELINE]:
        if all((root / key / name / "scores.json").is_file() for name, _ in splits):
            continue
        net = load("s16", key, study)
        for name, split in splits:
            if (root / key / name / "scores.json").is_file():
                continue
            work = tmp / name
            work.mkdir()
            outputs = {}

            def record(x, tasks, net=net, outputs=outputs):
                y = net(x, tasks=tasks)
                outputs[str(len(outputs))] = y["pose"].cpu().numpy()
                return y

            result = s16(record, SimpleNamespace(split=split, batch=8, limit=None))
            if (
                any(x.dtype != np.int16 for x in outputs.values())
                or sum(len(x) for x in outputs.values()) != result["images"]
            ):
                raise ValueError("Missing integer outputs")
            np.savez(work / "pose.npz", **outputs)
            save("s16", key, name, split, result, work, study)
        del net
    pending = [k for k in keys if not (root / k / "person/scores.json").is_file()]
    if pending:
        views = {k: PersonView(load("s16", k, study)) for k in pending}
        results = people(views, tmp, records=study is not None)
        for key in pending:
            save(
                "s16",
                key,
                "person",
                "coco-person",
                {"integer": results[key]},
                tmp / key,
                study,
            )


def poses(keys, root, tmp, study=None):
    from compare import inputs, to_samples
    from f2_deploy.runtime import _source_api

    _source_api()
    from whole_result.vendor import _setup_vendor

    _setup_vendor(cpu=False)
    from research.float_common import setup
    from research.float_evaluation import build_metric

    setup()
    keys = [k for k in keys if not (root / k / "coco/scores.json").is_file()]
    if not keys:
        return
    nets = {key: load("m04", key, study) for key in keys}
    loader, coco, expected = inputs("val")
    metrics = {}
    for key in keys:
        (tmp / key).mkdir()
        metrics[key] = build_metric(
            coco, loader.dataset.metainfo, tmp / key / "integer"
        )
    seen = []
    for i, batch in enumerate(loader):
        samples = [s.cpu().to_dict() for s in batch["data_samples"]]
        seen.extend(int(s["id"]) for s in samples)
        rgb = torch.stack(batch["inputs"]).cuda().flip(1)
        for key, net in nets.items():
            y = net(rgb)
            if y["xy"].dtype != torch.int16 or y["score"].dtype != torch.int16:
                raise TypeError("Invalid output type")
            xy = y["xy"].float().cpu().numpy() / 128
            score = y["score"].float().cpu().numpy() / 32768
            metrics[key].process(None, list(to_samples(samples, xy, score)))
        if i % 100 == 0:
            print(
                "COCO",
                len(seen),
                "crops per policy, scan saturations",
                [int(net.counts[:, 0].sum()) for net in nets.values()],
                flush=True,
            )
    if sorted(seen) != expected or len(seen) != 104125 or len(coco.imgs) != 5000:
        raise ValueError("Unexpected pose validation partition")
    for key in keys:
        metric = metrics[key]
        with contextlib.redirect_stdout(io.StringIO()):
            stats = metric.compute_metrics(metric.results)
        counts = nets[key].counts.tolist()
        if sum(c[1] for c in counts) != len(seen) * 847872:
            raise ValueError("Missing scans")
        result = {
            "crops": len(seen),
            "images": len(coco.imgs),
            "scores": {k: float(v) * 100 for k, v in stats.items()},
            "scan_saturations_updates": counts,
        }
        save("m04", key, "coco", "val", result, tmp / key, study)


@torch.inference_mode()
def main(tag):
    setup_env(tag)
    keys = frozen(tag)
    root = home(tag) / "formal"
    root.mkdir(parents=True, exist_ok=True)
    print("Formal", tag, keys, flush=True)
    with TemporaryDirectory(dir=root) as tmp:
        (baseball if tag == "s16" else poses)(keys, root, Path(tmp))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(REGIONS))
    main(p.parse_args().tag)
