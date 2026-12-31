"""Reuse the project BBAT validation and MLB test with fixed weights and AP postprocessing."""

import gc
import hashlib
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import act_plan as p
from sweep_det import dispatch, evidence


def target(name):
    return p.WORK / "sports" / name / "scores.json"


def evaluate(name, source):
    from pathlib import Path

    from act_ops import install
    from infer import IntegersOnly
    from score_integer import s16

    path = target(name)
    stamp = dict(
        name=name, qms=p.QMS["s16"], dataset=source, **evidence(name[:-1], __file__)
    )
    if path.exists():
        assert p.read(path)["design"] == stamp
        return
    model, stats = install(p.load("s16"), "s16", name)
    previous = p.read(p.SYS.parent / "sports/c6ptq.json")
    assert previous["source"] == source and previous["qms"] == p.QMS["s16"]
    data = {"design": stamp}
    for key, split, count in (("bbat", "formal-val", 683), ("mlb", "test", 408)):
        stats.reset()
        outputs = []
        guard = IntegersOnly()

        def forward(pixels, tasks, outputs=outputs, guard=guard):
            with guard:
                out = model(pixels, tasks=tasks)
            outputs.append(out["pose"].contiguous().cpu().numpy().tobytes())
            return out

        with TemporaryDirectory(dir=p.WORK) as tmp:
            info = s16(
                forward,
                SimpleNamespace(
                    split=split, batch=8, integer_only=True, out=Path(tmp), limit=None
                ),
            )
            raw = b"".join(outputs)
            assert (
                len(raw) == count * 300 * 12 * 2
                and guard.ops > 0
                and info["images"] == count
            )
            data[key] = info
            data[key + "_outputs"] = hashlib.sha256(raw).hexdigest()
            data[key + "_ops"] = guard.ops
            data[key + "_types"] = sorted(guard.types)
            data[key + "_sites"] = stats.report()
            if name == "input8":
                assert (
                    previous[key] == info
                    and previous[key + "_outputs"] == data[key + "_outputs"]
                )
            out = path.with_name(key + ".bin")
            out.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / "pred.bin").write_bytes(raw)
            (Path(tmp) / "pred.bin").replace(out)
            assert p.sha(out) == data[key + "_outputs"]
    assert data["bbat"]["bat"]["gt"] == 539 and data["bbat"]["ball"]["gt"] == 393
    assert (
        data["bbat"]["points"]["visible"] == 1064 and data["mlb"]["ball"]["gt"] == 408
    )
    p.write(path, data)
    print(
        p.current(),
        name,
        "BBAT Ball, Bat and MLB Ball",
        *(
            round(data[k][c + "_ap"]["AP50_95"] * 100, 5)
            for k, c in (("bbat", "ball"), ("bbat", "bat"), ("mlb", "ball"))
        ),
        flush=True,
    )


def main():
    import torch
    from study27 import baseball

    path = baseball.DIR / "sources.json"
    torch.manual_seed(1221)
    with baseball.locations(), torch.inference_mode():
        assert baseball.identity() == p.read(path)
        for name in os.environ["ACT_CASES"].split():
            evaluate(name, p.sha(path))
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    dispatch(__file__, main, target, "sports")
