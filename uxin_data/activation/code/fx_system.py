"""YOLO-only post-SiLU control and combined results on its own recomputed crops."""

from unittest.mock import patch

import act_plan as p
import act_records as a
import fx_det
import fx_intervals
import fx_pose
import fx_records as r
import fx_tables
from fx_records import OUT, case, diff


def validate(y):
    b = int(y[-1])
    ref = f"uniform{b}"
    current = p.read(a.target(y))
    original = p.read(a.target(ref))
    new = p.read(a.sport(y))
    base = p.read(a.sport(ref))
    assert new["design"]["dataset"] == base["design"]["dataset"]
    assert current["shapes"] == original["shapes"] == 28
    scorers = [p.read(a.target(n).with_name("scores.json")) for n in [y, ref]]
    assert {d["implementation"] for d in scorers} == {
        p.sha(p.DATA / "yolo_coco/code/score.py")
    }
    assert scorers[0]["scorer"] == scorers[1]["scorer"]

    def items(rows):
        return {
            (v["site"], v["kind"]): tuple(
                v[n]
                for n in ("group", "bits", "step_bits", "region", "values", "calls")
            )
            for v in rows
        }

    for x, z in [
        (current, original),
        (
            {"sites": new["bbat_sites"], "types": new["bbat_types"]},
            {"sites": base["bbat_sites"]},
        ),
        (
            {"sites": new["mlb_sites"], "types": new["mlb_types"]},
            {"sites": base["mlb_sites"]},
        ),
    ]:
        assert items(x["sites"]) == items(z["sites"])
        assert not any("float" in t for t in x["types"])
    sites = current["sites"]
    assert sum(s["kind"] == "input" for s in sites) == 152
    assert {s["bits"] for s in sites} == {b}
    post = {s["site"] for s in sites if s.get("silu")}
    exact = {s["site"] for s in sites if s.get("int32_branch")}
    assert len(post) == 121 and exact < post
    assert all(not s.startswith("23.") for s in exact)
    return post, exact


def publish():
    dets = []
    seen = None
    sources = []
    for b in p.BITS:
        ref = f"uniform{b}"
        y = f"fxdet{b}"
        dets.append(a.detector(ref))
        with patch.object(a, "evidence", fx_det.evidence):
            dets.append(a.detector(y))
        sets = validate(y)
        assert seen is None or seen == sets
        seen = sets
        sources.append(
            {
                "detector": y,
                "source": p.sha(a.target(y)),
                "scores": p.sha(a.target(y).with_name("scores.json")),
                "sports": p.sha(a.sport(y)),
                "crops": p.sha(a.crop_dir(y) / "proof.json"),
            }
        )
    ci = list(fx_intervals.results())
    lookup = {z["detector"]: z for z in dets}
    for item in ci:
        key = (
            ("" if item["dataset"] == "coco" else item["dataset"] + "_")
            + item["category"]
            + "_AP"
        )
        assert (
            abs(item["post_silu_int32_AP"] - lookup["fxdet" + str(item["bits"])][key])
            < 1e-8
        )
        assert (
            abs(item["baseline_AP"] - lookup["uniform" + str(item["bits"])][key]) < 1e-8
        )
    p.table(OUT / "detectors.csv", dets)
    p.table(OUT / "detector_deltas.csv", ci)
    p.table(OUT / "detector_audit.csv", sources)
    post, exact = seen
    p.table(
        OUT / "yolo_silu.csv",
        ({"site": s, "int32_read": int(s in exact)} for s in sorted(post)),
    )
    print("YOLO SiLU outputs", len(post), "exact non-product consumers", len(exact))


def publish_combined():
    pairs = fx_pose.pairs("fxdet")
    assert len(pairs) == len(set(pairs)) == 15
    rows = []
    for b in p.BITS:
        for tag in ("ref", "act", "both"):
            record = r.row(b, tag, True)
            ref = case(b, "base" if tag == "ref" else tag)
            k = case(b, tag, True)
            assert (
                record["boxes"]
                == p.read(a.target(k[0]).with_name("scores.json"))["metrics"][
                    "person_boxes"
                ]
            )
            for label, base in (("yolo", ref), ("pose", case(b, "ref", True))):
                record.update(
                    {label + "_" + key: value for key, value in diff(k, base).items()}
                )
            rows.append(record)
    p.table(OUT / "combined.csv", rows)
    p.table(OUT / "combined_audit.csv", fx_tables.audit(pairs))


if __name__ == "__main__":
    publish()
    publish_combined()
