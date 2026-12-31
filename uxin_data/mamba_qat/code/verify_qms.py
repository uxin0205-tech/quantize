"""Run the delivered B1 models and compare them with the saved batched COCO predictions."""

import os
import sys

import design as d
import numpy as np

RUNTIME = d.DEST / "models/runtime"
REPORT = d.WORK / "package_checks.json"


def check():
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    sys.path.insert(0, str(RUNTIME))
    import stream_infer
    import torch
    from infer import IntegersOnly

    assert stream_infer.ROOT == RUNTIME
    assert d.sha(RUNTIME / "SHA256SUMS") == d.read(d.WORK / "bundled.json")["manifest"]
    spec = stream_infer.options()
    assert tuple(spec["profiles"]) == d.RUNS
    verified = stream_infer.verify(RUNTIME, d.RUNS, machine=True)
    fixed = {}
    for prof in d.DETECTORS:
        folder = d.plan.SYS / "crops" / prof
        source = d.read(d.WORK / prof / "inputs.json")
        assert d.sha(folder / "rgb.npy") == source["crops"]["rgb"]
        rgb = np.load(folder / "rgb.npy", mmap_mode="r")
        idx = [0, len(rgb) // 2, len(rgb) - 1]
        fixed[prof] = (idx, torch.from_numpy(rgb[idx]).cuda())
    with torch.inference_mode():
        for name in d.RUNS:
            net = stream_infer.load_model(name, RUNTIME)
            net.counts.zero_()
            for prof, (idx, x) in fixed.items():
                path = d.WORK / prof / "raw" / (name + ".npz")
                assert d.sha(path) == d.read(path.with_suffix(".json"))["outputs"]
                with IntegersOnly() as guard:
                    predict = stream_infer.evaluate(net, x, 1)
                assert guard.ops > 0
                with np.load(path) as ref:
                    assert set(ref.files) == predict.keys()
                    for k, v in predict.items():
                        np.testing.assert_array_equal(
                            v.cpu().numpy(), ref[k][idx], err_msg=f"{name} {prof} {k}"
                        )
            assert net.counts[:, 0].sum().item() == 0
            assert net.counts[:, 1].sum().item() == 847872 * len(d.DETECTORS) * 3
            print("COCO samples verified", name, flush=True)
    verified["coco_samples"] = {prof: idx for prof, (idx, _) in fixed.items()}
    d.write(REPORT, verified)


if __name__ == "__main__":
    d.queue(__file__, d.WORK / "verify-models", [REPORT], check)
