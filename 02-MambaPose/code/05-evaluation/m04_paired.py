"""M04 image-paired bootstrap with exact tie handling in the original COCO reducer."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from region_layout import read, write

from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .selection import verify_ledgers

SEED = 1220
DRAWS = 1000
N = 5000


def contrasts(lock):
    pairs = {}
    for tier, row in lock["chosen"].items():
        ctrls = {"w8": BASE, "control": lock["controls"][tier]}
        ctrls.update(
            {
                k: v
                for k, v in lock["comparisons"][tier].items()
                if not k.startswith("diagnostic_")
            }
        )
        for name, ctrl in ctrls.items():
            pairs[tier + "_minus_" + name] = (row["key"], ctrl)

    def three(prefix):
        return "_".join([prefix + "4"] * 3 + ["w8"])

    for a, b in (
        ("t", "w"),
        ("t", "lsq"),
        ("t", "c"),
        ("t", "n"),
        ("n", "c"),
        ("b", "lsq"),
        ("t", "b"),
        ("f", "t"),
    ):
        pairs["4448_" + a + "_minus_" + b] = (three(a), three(b))
    for a, b in (("s", "t"), ("u", "t"), ("d", "u"), ("s", "u"), ("s", "d")):
        pairs["scan_" + a + "_minus_" + b] = (f"t4_{a}4_t4_w8", f"t4_{b}4_t4_w8")
    pairs["attention4_q_minus_t"] = ("t4_t4_q4_w8", three("t"))
    for a, b in (("f", "t"), ("f", "r"), ("q", "t"), ("i", "t"), ("q", "f")):
        pairs["attention3_" + a + "_minus_" + b] = (f"t3_t3_{a}3_w8", f"t3_t3_{b}3_w8")
    pairs["bridge4_i_minus_t"] = ("t4_t4_z1i_w8", three("t"))
    low = "t3_t3_t3_w8"
    for key in (
        "w3_w3_w3_w8",
        "c3_c3_c3_w8",
        "t8g3_t8g3_t8g3_w8",
        "t3_t3_t3_lt0v",
        "t3_t3_t3_lt0d",
        "t3_t3_tb0v_w8",
        "t3_t3_tb0m_w8",
    ):
        pairs["3338_" + key + "_minus_t"] = (key, low)
    for code in "cdjlo":
        pairs["ss3_" + code + "_minus_t"] = (f"t3_ss0{code}_t3_w8", low)
    for a, b in (("c", "d"), ("j", "l"), ("j", "o")):
        pairs["ss3_" + a + "_minus_" + b] = (f"t3_ss0{a}_t3_w8", f"t3_ss0{b}_t3_w8")
    student = {m: f"qa0{m}b_qa0{m}s_qa0{m}t_w8" for m in "vmr"}
    for m, k in student.items():
        pairs["qa3_" + m + "_minus_t"] = (k, low)
    for a, b in (("m", "v"), ("v", "r")):
        pairs["qa3_" + a + "_minus_" + b] = (student[a], student[b])
    qb = {m: f"qb0{m}b_qb0{m}s_qb0{m}t_w8" for m in "pv"}
    for m, k in qb.items():
        pairs["qb3_" + m + "_minus_t"] = (k, low)
        pairs["qb3_" + m + "_minus_qa"] = (k, student["v"])
    pairs["qb3_v_minus_p"] = (qb["v"], qb["p"])
    pairs["qb3_v_minus_w8"] = (qb["v"], BASE)
    pairs["qb3_v_minus_t8g3"] = (qb["v"], "t8g3_t8g3_t8g3_w8")
    pairs["ss4358_c_minus_t"] = ("t4_ss2c_t5_w8", "t4_t3_t5_w8")
    pairs["ss4358_c_minus_d"] = ("t4_ss2c_t5_w8", "t4_ss2d_t5_w8")
    pairs["qc4448_v_minus_t"] = ("qc0vb_qc0vs_qc0vt_w8", three("t"))
    pairs["qc4358_v_minus_t"] = ("qc1vb_qc1vs_qc1vt_w8", "t4_t3_t5_w8")
    if {c for v in pairs.values() for c in v} != set(lock["formal_keys"]):
        raise ValueError("Missing formal contrasts")
    return pairs


def bootstrap(key, root=None):
    from paired_ap import aggregate_ap

    if root is None:
        root = study(TAG)
    folder = root / "formal" / key / "coco"
    truth = read(folder / "scores.json")
    file = folder / "integer.matches.npz"
    cache = root / "paired_draws" / (key + ".json")
    found = {
        "seed": SEED,
        "payload_sha256": truth["payload_sha256"],
        "matches_sha256": digest(file),
    }
    if cache.exists():
        report = read(cache)
        if (
            any(report[k] != v for k, v in found.items())
            or len(report["draws"]) != DRAWS
            or abs(report["point"] - truth["results"]["scores"]["AP"]) > 1e-8
        ):
            raise ValueError("Resampling inputs changed")
        return report
    with np.load(file, allow_pickle=False) as a:
        data = dict(a)
    ids = data["image_ids"]
    if (
        len(ids) != N
        or np.any(np.diff(ids) <= 0)
        or len(data["ngt"]) != N
        or len(data["offsets"]) != N + 1
        or data["offsets"][-1] != len(data["scores"])
    ):
        raise ValueError("Incomplete image set")
    found["membership"] = hashlib.sha256(
        ids.tobytes() + data["ngt"].tobytes()
    ).hexdigest()
    found["point"] = aggregate_ap(data)
    if abs(found["point"] - truth["results"]["scores"]["AP"]) > 1e-8:
        raise ValueError("Cannot reconstruct point AP")
    # Keep original sample order on ties, including repeated copies of one image.
    rng = np.random.default_rng(SEED)
    found["draws"] = [aggregate_ap(data, rng.integers(N, size=N)) for _ in range(DRAWS)]
    with TemporaryDirectory(dir=cache.parent) as tmp:
        stage = Path(tmp) / "data.json"
        write(stage, found)
        stage.rename(cache)
    print(key, found["point"], "draws", DRAWS, flush=True)
    return found


def main(workers, ready):
    lock = verify_ledgers(TAG)
    root = study(TAG)
    (root / "paired_draws").mkdir(exist_ok=True)
    keys = lock["formal_keys"]
    if ready:
        keys = [k for k in keys if (root / "formal" / k / "coco/scores.json").is_file()]
    if not keys:
        print("No completed batches")
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reports = dict(zip(keys, pool.map(bootstrap, keys), strict=True))
    if len({d["membership"] for d in reports.values()}) != 1 or any(
        v["payload_sha256"] != lock["records"][k]["payload_sha256"]
        for k, v in reports.items()
    ):
        raise ValueError("Unmatched images, annotations or model")
    if len(keys) != len(lock["formal_keys"]):
        print(len(keys), "of", len(lock["formal_keys"]), "ready")
        return
    results = {
        "images": N,
        "seed": SEED,
        "draws": DRAWS,
        "ap_points": {k: r["point"] for k, r in reports.items()},
        "differences": {},
    }
    for name, (candidate, ctrl) in contrasts(lock).items():
        a = reports[candidate]
        b = reports[ctrl]
        delta = np.asarray(a["draws"]) - np.asarray(b["draws"])
        results["differences"][name] = {
            "candidate": candidate,
            "control": ctrl,
            "difference": a["point"] - b["point"],
            "paired_percentile_95": np.percentile(delta, [2.5, 97.5]).tolist(),
        }
    write(root / "paired.json", results)
    print("AP contrasts", len(results["differences"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    p.add_argument("--ready", action="store_true")
    args = p.parse_args()
    main(args.workers, args.ready)
