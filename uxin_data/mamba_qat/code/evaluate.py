"""Replay full 5k COCO frames for each combination of independently trained models."""

import gc
import os
from time import monotonic

import design as d
from design import WORK, sha, write


def evaluate(group):
    import numpy as np
    import torch
    from final06.system_pose import save
    from predict import BATCH, predict
    from study27.control import current

    src = d.bank()
    assert BATCH == d.BATCH
    with torch.inference_mode():
        for profile in d.DETECTORS:
            pending = [
                n
                for n in d.cases(group)
                if not (WORK / profile / "raw" / (n + ".json")).exists()
            ]
            if not pending:
                continue
            rgb, _, signature = d.inputs(profile)
            folder = WORK / profile
            write(folder / "inputs.json", signature)
            print(current(), profile, len(rgb), "person crops", flush=True)
            pixels = torch.from_numpy(rgb.copy()).cuda()
            for name in pending:
                start = monotonic()
                record = d.model_record(name)
                model = d.model_path(name)
                assert record["key"] == d.key(name)
                assert sha(model / "weights.bin") == record["payload_sha256"]
                src.verify_file(d.key(name), model)
                spec = {
                    "input": sha(folder / "inputs.json"),
                    "model": record,
                    "batch": BATCH,
                    "joint_group": 4,
                }
                values, audit = predict(model, pixels)
                if (profile, name) == ("c6ptq", "ptq"):
                    original = d.study.RAW / "n7.npz"
                    assert sha(original) == d.proof()["results"]["n7"]["raw_sha256"]
                    with np.load(original) as f:
                        assert values.keys() == set(f.files)
                        for k, v in values.items():
                            np.testing.assert_array_equal(v, f[k])
                    print(
                        "PTQ integer outputs reproduced for all",
                        len(rgb),
                        "crops",
                        flush=True,
                    )
                data = folder / "raw" / (name + ".npz")
                save(data, values)
                write(
                    data.with_suffix(".json"),
                    dict(outputs=sha(data), spec=spec, **audit),
                )
                print(
                    current(),
                    profile,
                    name,
                    round(monotonic() - start, 1),
                    "s",
                    flush=True,
                )
                gc.collect()
            del pixels
            torch.cuda.empty_cache()


if __name__ == "__main__":
    group = os.environ.get("QAT_GROUP", "ptq")
    paths = [
        WORK / p / "raw" / (n + ".json") for p in d.DETECTORS for n in d.cases(group)
    ]
    d.queue(__file__, WORK / f"eval-{group}", paths, lambda: evaluate(group))
