"""Paired M04 integer inference. The GPU queue writes raw predictions only."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import MethodType

from plan import (
    CASES,
    CHECK,
    DEPLOY,
    NEW,
    ORIGIN,
    ROM,
    RUNS,
    WORK,
    bank,
    gpu_queue,
    inputs,
    key,
)

BATCH = 32
RAW = WORK / "raw"


def export(source, method, folder):
    from adaptive.storage import validate
    from final06.protocol import read, sha

    if method == CHECK:
        model = read(ORIGIN / "locked.json")["chosen"]["balanced"]["key"]
    else:
        model = key(method)
        bits = 8 if method == "w8" else CASES[method][1]
        assert source.info(method)["bits"] == bits
        # Only the 17 ordinary Backbone matrices and their own biases may change.
        for k, fields in source.components(model).items():
            if source.owners.get(k) != "backbone":
                assert fields is source.cache["w8"][k]
            elif k in source.matrices:
                validate(fields, bits, source.entries[k]["shape"])
    record = source.export(model, folder)
    source.verify_file(model, folder)
    assert record["payload_sha256"] == sha(folder / "weights.bin")
    if method in NEW:
        assert (
            record["bank_hashes"][method] == read(WORK / "fit.json")["checked"][method]
        )
    elif method == CHECK:
        from adaptive.stream_decode import recover

        files = recover((DEPLOY / "models/w6467.qms").read_bytes())
        for name in ("weights.bin", "tables.npz", "sites.json"):
            assert files[name] == (folder / name).read_bytes()
    else:
        archive = read(ORIGIN / "dev" / (model + ".json"))
        assert record["payload_sha256"] == archive["payload_sha256"]
        assert record["bank_hashes"] == archive["bank_hashes"]
    return record


def predict(folder, pixels):
    import torch
    from adaptive.graph_replay import Replay
    from direct16 import bind
    from final06.pose_reader import read as joint4
    from infer import IntegersOnly, network

    tag, net = network(folder)
    assert tag == "m04" and not net.unused
    net.read = MethodType(joint4, net)
    bind(net, ROM, "m04")
    sample = pixels[:BATCH]
    with IntegersOnly() as guard:
        single = net(sample[:1])
    replay = Replay(net, sample, audit=IntegersOnly)
    net.counts.zero_()
    outputs = []
    for group in pixels.split(BATCH):
        outputs.append(replay(group) if len(group) == BATCH else net(group))
    merged = {k: torch.cat([o[k] for o in outputs]).cpu().numpy() for k in single}
    scans = net.counts.tolist()
    assert scans == [[0, n * len(pixels)] for n in (294912, 221184, 221184, 110592)]
    # Compare single-person eager inference with graph replay at both ends and middle.
    for i in (0, len(pixels) // 2, len(pixels) - 1):
        row = single if i == 0 else net(pixels[i : i + 1])
        for k, x in row.items():
            assert (x.cpu().numpy()[0] == merged[k][i]).all(), (k, i)
    assert guard.ops > 0
    return merged, {"scans": scans, "types": sorted(guard.types), "ops": guard.ops}


def sweep():
    # Match the original development engine's normal compiler settings. The
    # standalone B1 deployment run serves as an independent numerical control.
    os.environ.pop("DISABLE_PTXAS_OPT", None)
    import torch
    from final06.protocol import read, sha, write
    from final06.system_pose import save
    from study27.control import current

    rgb, _, signature = inputs()
    write(WORK / "inputs.json", signature)
    print(current(), "C6 PTQ", len(rgb), "crops", flush=True)
    source = bank()
    with torch.inference_mode():
        pixels = torch.from_numpy(rgb.copy()).cuda()
        for i, method in enumerate(RUNS, 1):
            start = monotonic()
            dest = RAW / (method + ".json")
            data = dest.with_suffix(".npz")
            with TemporaryDirectory(dir=WORK) as tmp:
                folder = Path(tmp) / "model"
                model = export(source, method, folder)
                spec = {
                    "input": sha(WORK / "inputs.json"),
                    "model": model,
                    "batch": BATCH,
                    "joint_group": 4,
                }
                if dest.exists():
                    old = read(dest)
                    assert old["spec"] == spec and old["outputs"] == sha(data)
                    continue
                print(current(), i, "/", len(RUNS), method, flush=True)
                results, audit = predict(folder, pixels)
                save(data, results)
                write(dest, {"spec": spec, "outputs": sha(data), **audit})
                print(
                    current(),
                    method,
                    "seconds",
                    round(monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    if not sys.argv[1:] and not (WORK / "fit.json").is_file():
        raise SystemExit("Complete fit.py before evaluating C6 crops")
    gpu_queue(sweep, [RAW / (m + ".json") for m in RUNS])
