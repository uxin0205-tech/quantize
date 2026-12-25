"""Study uniform E-1 tables and two static INT16 state scales on the M04 development split."""

import argparse
import contextlib
import io
import json
from pathlib import Path

import torch

from archive import HERE, model, setup_env
from m04_integer import M04, scan


class Study:
    def __init__(self, net, uniform):
        self.ids = {id(values[-1]): values[0] for values in net.scans.values()}
        self.uniform = uniform
        self.static = {}
        self.mode = "fit"
        self.calls = 0

    def __call__(self, u, delta, b, c, skip, bias, curves, sp, diagnostics):
        i = self.ids[id(curves)]
        self.calls += 1

        def schedule(s):
            if self.mode == "fit":
                peak = s.amax(0, keepdim=True)
                self.static[i] = (
                    torch.maximum(self.static[i], peak) if i in self.static else peak
                )
            if self.mode == "fixed_q10":
                return torch.full_like(s, 10)
            if self.mode == "static_per_channel":
                return self.static[i].expand_as(s)
            return s

        table = self.uniform[i] if self.mode == "uniform_rom" else curves
        return scan(
            u, delta, b, c, skip, bias, table, sp, diagnostics, schedule=schedule
        )


@torch.inference_mode()
def main(case, folder):
    setup_env("m04")
    ref = model("m04")
    from compare import inputs, to_samples
    from research.data import partition_id, train_loader
    from research.float_evaluation import build_metric
    from scan_study.portable import blocks

    uniform = []
    for mod in blocks(ref.model).values():
        codes = (mod._transition_nodes * 255).round().clamp(0, 255).int()
        uniform.append((((codes * 32768 + 127) // 255) - 16384).short().contiguous())
    del ref
    net = M04(HERE / "runs/m04" / case)
    study = Study(net, uniform)
    net.run_scan = study
    train = train_loader("fit", seed=1219, workers=2, batch_size=32)
    fitting = set()
    for batch in train:
        samples = batch["data_samples"]
        assert all(partition_id(s.img_id) < 980 for s in samples)
        fitting.update(int(s.id) for s in samples)
        net(torch.stack(batch["inputs"]).cuda().flip(1))
        if len(fitting) >= 128:
            break
    del train
    if len(fitting) != 128 or len(study.static) != 4:
        raise ValueError("Calibration mismatch")
    print("Fixed shifts fitted on 128 crops", flush=True)
    loader, coco, expected = inputs("dev")
    if fitting.intersection(expected):
        raise ValueError("Calibration overlap")
    folder.mkdir(parents=True, exist_ok=False)
    modes = ["fixed_q10", "static_per_channel", "uniform_rom"]
    metrics = {
        k: build_metric(coco, loader.dataset.metainfo, folder / k) for k in modes
    }
    counts = {k: torch.zeros_like(net.counts) for k in modes}
    ids = []
    for batch in loader:
        samples = [s.cpu().to_dict() for s in batch["data_samples"]]
        ids.extend(int(s["id"]) for s in samples)
        rgb = torch.stack(batch["inputs"]).cuda().flip(1)
        for k in modes:
            study.mode = k
            net.counts = counts[k]
            y = net(rgb)
            xy = y["xy"].float().cpu().numpy() / 128
            weights = y["score"].float().cpu().numpy() / 32768
            metrics[k].process(None, list(to_samples(samples, xy, weights)))
    if sorted(ids) != expected:
        raise ValueError("Validation split mismatch")
    result = {}
    for k in modes:
        with contextlib.redirect_stdout(io.StringIO()):
            values = metrics[k].compute_metrics(metrics[k].results)
        result[k] = {
            "ap": float(values["AP"]) * 100,
            "scan_saturations_updates": counts[k].tolist(),
        }
        print(k, result[k], flush=True)
    (folder / "scores.json").write_text(
        json.dumps(
            {
                "case": case,
                "split": "dev",
                "crops": len(ids),
                "fit": len(fitting),
                "results": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="packed_mix30")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.case, args.out)
