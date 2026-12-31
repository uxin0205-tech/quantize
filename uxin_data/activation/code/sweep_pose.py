"""Every YOLO width gets its own person crops. Cross them with all five M04 widths."""

import gc
import os
import sys
from time import monotonic

import act_plan as p
import numpy as np
from sweep_det import evidence

BATCH = 32
OUT = p.WORK / "pose"


def pairs(scope):
    cases = p.conditions(scope)
    all_pairs = [(y, pose) for y in cases for pose in cases]
    if scope == "uniform":
        all_pairs.extend(
            [("input8", m) for m in cases] + [(y, "input8") for y in cases]
        )
    # Process the five equal-width conditions first within their own crop cache.
    return sorted(
        all_pairs,
        key=lambda pair: (
            pair[0] == "input8" and scope == "uniform",
            -int(pair[0][-1]),
            pair[0] != pair[1],
            -int(pair[1][-1]),
        ),
    )


def dest(y, m):
    return OUT / y / "raw" / (m + ".json")


def crop_dir(name):
    return p.WORK / "coco/crops" / name


def geometry(name, *, check_rgb=True):
    root = crop_dir(name)
    proof = p.read(root / "proof.json")
    det = p.WORK / "detectors" / name
    assert proof["profile"] == name and proof["source"] == p.sha(
        p.WORK / "coco/sources.json"
    )
    assert (
        proof["boxes"]
        == p.sha(det / "boxes.json")
        == p.read(det / "scores.json")["predictions"]["boxes"]
    )
    assert proof["geometry"] == p.sha(root / "geometry.npz")
    if check_rgb:
        assert proof["rgb"] == p.sha(root / "rgb.npy")
    rows = p.read(det / "boxes.json")
    assert len(rows) == proof["n"]
    with np.load(root / "geometry.npz") as z:
        geo = dict(z)
    np.testing.assert_array_equal(geo["ids"], [r["image_id"] for r in rows])
    np.testing.assert_array_equal(
        geo["score"], np.array([r["score"] for r in rows], np.float32)
    )
    boxes = np.array([r["bbox"] for r in rows], np.float32)
    boxes[:, 2:] += boxes[:, :2]
    np.testing.assert_array_equal(geo["bbox"], boxes)
    return geo, proof


def predict(net, stats, pixels):
    import torch
    from adaptive.graph_replay import Replay
    from infer import IntegersOnly

    with IntegersOnly() as guard:
        single = net(pixels[:1])
    assert guard.ops > 0
    graph = Replay(net, pixels[:BATCH], audit=IntegersOnly)
    stats.reset()
    net.counts.zero_()
    outs = [
        graph(group) if len(group) == BATCH else net(group)
        for group in pixels.split(BATCH)
    ]
    merged = {k: torch.cat([o[k] for o in outs]).cpu().numpy() for k in single}
    assert set(merged) == {"xy", "selected", "score"}
    assert merged["xy"].shape == (len(pixels), 17, 2)
    assert merged["score"].dtype == merged["xy"].dtype == np.int16
    assert merged["selected"].min() >= 0 and merged["selected"].max() < 48
    scans = net.counts.tolist()
    assert [q[1] for q in scans] == [
        a * len(pixels) for a in (294912, 221184, 221184, 110592)
    ]
    sites = stats.report()
    assert sum(r["kind"] == "input" for r in sites) == 63
    for i in (0, len(pixels) // 2, len(pixels) - 1):
        row = single if not i else net(pixels[i : i + 1])
        for key, val in row.items():
            np.testing.assert_array_equal(
                val.cpu().numpy()[0], merged[key][i], err_msg=f"{i} {key}"
            )
    return merged, {
        "scans": scans,
        "sites": sites,
        "ops": guard.ops,
        "types": sorted(guard.types),
    }


def baseline(values):
    path = p.PRIOR / "raw/ptq.npz"
    old = p.read(path.with_suffix(".json"))
    assert old["outputs"] == p.sha(path)
    assert old["spec"]["model"]["payload_sha256"] == p.PAYLOAD["m04"]
    with np.load(path) as f:
        assert values.keys() == set(f.files)
        for k, v in values.items():
            np.testing.assert_array_equal(v, f[k])
    print("A8 matches all 11,008 prior integer pose predictions", flush=True)


def main():
    import torch
    from act_ops import install
    from final06.system_pose import save

    last = None
    pixels = None
    with torch.inference_mode():
        for y, m in pairs(os.environ["ACT_SCOPE"]):
            to = dest(y, m)
            signature = dict(
                detector=y,
                pose=m,
                boxes=p.sha(crop_dir(y) / "proof.json"),
                qms=p.QMS["m04"],
                batch=BATCH,
                **evidence(m[:-1], __file__),
            )
            if to.is_file():
                saved = p.read(to)
                assert saved["design"] == signature and saved["raw"] == p.sha(
                    to.with_suffix(".npz")
                )
                continue
            if y != last:
                del pixels
                gc.collect()
                torch.cuda.empty_cache()
                _, proof = geometry(y)
                rgb = np.load(crop_dir(y) / "rgb.npy", mmap_mode="c")
                assert rgb.shape == (proof["n"], 3, 256, 192) and rgb.dtype == np.uint8
                pixels = torch.from_numpy(rgb).cuda()
                print(p.current(), y, len(pixels), "person crops", flush=True)
                last = y
            start = monotonic()
            net, stats = install(p.load("m04"), "m04", m)
            values, report = predict(net, stats, pixels)
            if y == m == "input8":
                baseline(values)
            path = to.with_suffix(".npz")
            save(path, values)
            p.write(
                to,
                {"design": signature, "n": len(pixels), "raw": p.sha(path), **report},
            )
            print(
                p.current(),
                y,
                m,
                round(monotonic() - start, 2),
                "s",
                "scan saturations",
                sum(z[0] for z in report["scans"]),
                "clipped",
                sum(r["clipped"] for r in report["sites"]),
                flush=True,
            )
            del net, stats
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        p.jobs()
        assert sys.argv[1] in p.SCOPES
        os.environ["ACT_SCOPE"] = sys.argv[1]
    scope = os.environ["ACT_SCOPE"]
    p.queue(__file__, "pose-" + scope, [dest(*k) for k in pairs(scope)], main)
