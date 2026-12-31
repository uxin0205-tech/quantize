"""Official BBAT and MLB splits, from the same serialized, one-class QMS as COCO."""

import gc
import hashlib
import importlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from assess import check_bundle, freeze, load_net
from config import WORK, read, sha, write
from package_qat import RUNTIME, pack
from run import run, worker
from study27.control import current


def result(name):
    return WORK / "sports" / (name + ".json")


def output(name, task):
    return WORK / "predictions" / (name + "-" + task + ".bin")


def fields(name, d):
    return dict(
        ball_AP=100 * d["bbat"]["ball_ap"]["AP50_95"],
        bat_AP=100 * d["bbat"]["bat_ap"]["AP50_95"],
        ball_F1=100 * d["bbat"]["ball"]["f1"],
        bat_F1=100 * d["bbat"]["bat"]["f1"],
        endpoints=100 * d["bbat"]["points"]["point10"] / d["bbat"]["points"]["visible"],
        mlb_AP=100 * d["mlb"]["ball_ap"]["AP50_95"],
        mlb_F1=100 * d["mlb"]["ball"]["f1"],
    )


def real_examples(name, examples):
    """The synthetic fixture can return empty rows. Also check live, sparse B1 boxes.

    AP uses unthresholded dense predictions. Here compare the integer values that
    survive each deployment threshold, including endpoints for bats only.
    """
    from adaptive.resident_measure import standalone

    def rows(raw, cat):
        width, floor = ((6, 9012), (12, 4916))[cat]
        return sorted(
            tuple(r[:width]) for r in raw.tolist() if r[5] == cat and r[4] >= floor
        )

    assert set(examples) == {0, 1}
    root = RUNTIME
    assert (
        sha(root / "models" / (name + ".qms"))
        == read(root / "fixtures.json")["files"][name]
    )
    output = {}
    with standalone(root) as api:
        cli = importlib.import_module("stream_infer")
        with api.IntegersOnly() as guard:
            model = cli.load_model(name, root)
            for cat, (image, dense) in examples.items():
                sparse = model(image)["pose"][0].contiguous().cpu().numpy()
                actual = rows(sparse, cat)
                assert actual and actual == rows(dense, cat)
                output[("ball", "bat")[cat]] = dict(
                    rgb_sha256=hashlib.sha256(
                        image.cpu().numpy().tobytes()
                    ).hexdigest(),
                    detections=len(actual),
                    values=actual,
                )
        assert guard.ops > 0
    return output


def evaluate(name, rec, source):
    import torch
    from infer import IntegersOnly
    from score_integer import s16

    model = check_bundle(name, rec)
    path = result(name)
    if not path.is_file():
        with TemporaryDirectory(dir=WORK) as temp:
            folder = Path(temp)
            net = load_net(name, folder)
            row = dict(run=name, key=rec["key"], qms=model["qms"], source=source)
            examples = {}
            for task, split, n in (("bbat", "formal-val", 683), ("mlb", "test", 408)):
                print(current(), name, split, flush=True)
                guard = IntegersOnly()
                pred = []

                def forward(pixels, tasks, guard=guard, pred=pred):
                    with guard:
                        out = net(pixels, tasks=tasks)
                    assert out["pose"].dtype == torch.int16
                    batch = out["pose"].contiguous().cpu().numpy()
                    if len(examples) < 2:
                        for cat, floor in enumerate((9012, 4916)):
                            if cat not in examples:
                                valid = (batch[:, :, 5] == cat) & (
                                    batch[:, :, 4] >= floor
                                )
                                for i in valid.any(axis=1).nonzero()[0][:1]:
                                    examples[cat] = (
                                        pixels[i : i + 1].clone(),
                                        batch[i].copy(),
                                    )
                    pred.append(batch.tobytes())
                    return out

                scores = s16(
                    forward,
                    SimpleNamespace(
                        split=split, batch=8, integer_only=True, out=folder, limit=None
                    ),
                )
                assert scores["images"] == n and guard.ops > 0
                assert len(examples) == 2
                raw = b"".join(pred)
                assert len(raw) == n * 300 * 12 * 2
                row[task] = scores
                row[task + "_outputs"] = hashlib.sha256(raw).hexdigest()
                row[task + "_ops"] = guard.ops
                row[task + "_types"] = sorted(guard.types)
                file = folder / "pred.bin"
                file.write_bytes(raw)
                dest = output(name, task)
                dest.parent.mkdir(exist_ok=True, parents=True)
                file.replace(dest)
            assert row["bbat"]["bat"]["gt"] == 539 and row["bbat"]["ball"]["gt"] == 393
            assert (
                row["bbat"]["bat"]["groups"] == 258 and row["mlb"]["ball"]["gt"] == 408
            )
            row["real_examples"] = real_examples(name, examples)
            write(path, row)
    saved = read(path)
    assert saved["qms"] == model["qms"] and saved["source"] == source
    assert all(saved["real_examples"][cat]["detections"] > 0 for cat in ("ball", "bat"))
    for task in ("bbat", "mlb"):
        assert saved[task + "_outputs"] == sha(output(name, task))
    print(
        current(),
        name,
        "official BBAT/MLB",
        *(round(x, 4) for x in fields(name, saved).values()),
        flush=True,
    )


def main():
    import torch
    from final06.runtime import verify_tree
    from study27 import baseball

    if not RUNTIME.exists():
        pack()
    verify_tree(RUNTIME)
    torch.manual_seed(1221)
    plan = freeze()
    with baseball.locations(), torch.inference_mode():
        src = baseball.DIR / "sources.json"
        assert baseball.identity() == read(src)
        source = sha(src)
        for name, record in plan.items():
            evaluate(name, record, source)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["worker"]:
        worker(main)
    elif not sys.argv[1:]:
        run(WORK / "sports-jobs", [result(t) for t in freeze()], __file__)
    else:
        raise SystemExit("Run without arguments")
