"""Immutable S16 validation manifest. The input sweep is fixed before evaluating COCO."""

import csv
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from report_layout import AP as AP
from report_layout import GROUPS as GROUPS
from report_layout import NAMES as NAMES

PUBLIC = Path(__file__).resolve().parents[1]
DATA = PUBLIC.parent
ROOT = DATA.parent
BASE = ROOT / ".work"
WORK = BASE / "yolo_coco"
ENGINE = BASE / "quantize"
ROM = ENGINE / "deploy/06-int16/rom"
COCO = BASE / "mambapose/dataset/coco"
ANNOTATIONS = COCO / "annotations/instances_val2017.json"
CACHE = WORK / "rgb"
MODELS = WORK / "models"
PLAN = WORK / "plan.json"
IMAGES = WORK / "inputs.json"
IDS = (1, 37, 39)
FLOORS = (0.25, 0.001, 0.001)
VENV = BASE / "yolo/.venv/bin/python"
WORK.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ENGINE), str(BASE / "system"), str(DATA / "int16/code")]
for k, v in dict(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="1",
    DISABLE_PTXAS_OPT="1",
    MPLCONFIGDIR=str(WORK / "mpl"),
    YOLO_CONFIG_DIR=str(WORK / "ultralytics"),
).items():
    os.environ[k] = v
from final06.protocol import RUN, SOURCE, SYSTEM, read, sha, write

FP = SYSTEM / SOURCE["s16"][0]
FULL = "w8_w8_w8_w8"
CONTROL = "vp6_nh5_vp7_vh6"


def plan():
    records, rows = {}, defaultdict(list)
    evidence = read(DATA / "yolo_neck/audit/evidence.json")
    for index, region in enumerate(GROUPS[:4]):
        report = (
            evidence[region]
            if index < 2
            else read(DATA / f"yolo_{region}/audit/evidence.json")
        )
        for r in report["records"]:
            if r["bits"] == 3 and r["variant"] != "Tri+":
                continue
            key = r["key"]
            entry = {
                k: r[k]
                for k in ("bank_hashes", "qms_sha256", "qms_bytes", "trimmed_sha256")
            }
            assert records.setdefault(key, entry) == entry
            rows[region].append(
                dict(
                    key=key,
                    method="Tri+" if r["bits"] == 3 else r["method"],
                    bits=r["bits"],
                    run=key.split("_")[index],
                )
            )
    z = read(DATA / "yolo_bbathead/z1fp/audit/evidence.json")["records"]
    for bits in (7, 6, 5, 4):
        for method, base in [
            ("C", "vp" + str(bits)),
            ("H", "vh" + str(bits) if bits != 5 else "bh5"),
        ]:
            for extra, name in [(False, base), (True, f"z{method.lower()}{bits}fp")]:
                src = z[name]
                key = src["key"]
                if extra:
                    records[key] = dict(
                        qms_sha256=src["qms_sha256"],
                        qms_bytes=src["qms_bytes"],
                        trimmed_sha256=src["one_class"]["sha256"],
                        package=f".work/z1fp/models/{name}.qms",
                    )
                assert records[key]["qms_sha256"] == src["qms_sha256"]
                rows["z1fp"].append(
                    dict(
                        key=key,
                        method=method + (" + Z1FP" if extra else ""),
                        bits=bits,
                        run=name,
                    )
                )
    qms = DATA / "yolo_qat/models"
    # The live QAT collection narrowed to C6 after this validation was frozen.
    # Preserve the original manifest, including the exact seven C5 test cases.
    snapshot = BASE / "yolo_qat/excluded/two-backbones/models"
    index = (snapshot if snapshot.is_dir() else qms) / "index.csv"
    with index.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            name = r["profile"]
            item = read(BASE / f"yolo_qat/models/{name}/model.json")
            key = item["key"]
            assert r["sha256"] == item["qms"]
            if key not in records:
                records[key] = dict(
                    qms_sha256=r["sha256"],
                    qms_bytes=int(r["bytes"]),
                    trimmed_sha256=item["reduction"]["sha256"],
                    package=str((qms / r["weights"]).relative_to(ROOT)),
                )
            assert records[key]["qms_sha256"] == r["sha256"]
            rows["qat"].append(
                dict(
                    key=key,
                    method=r["phase"],
                    bits=int(r["backbone"][1:]),
                    run=name,
                    seed=r["seed"],
                    divisor=r["lr_divisor"],
                )
            )
    assert (
        list(map(len, rows.values())) == [18, 22, 22, 22, 16, 14]
        and len(records) == 102
    )
    assert sha(FP) == SOURCE["s16"][1]
    write(
        PLAN,
        dict(
            models=records,
            series=rows,
            fp32=sha(FP),
            annotations=sha(ANNOTATIONS),
            flip=False,
            categories=IDS,
            thresholds=FLOORS,
            images=5000,
        ),
    )
    print("Frozen", len(records), "integer models + FP32", flush=True)


def inputs():
    import cv2
    import numpy as np
    from run_single_view import rect640_rgb

    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True)
    labels = read(ANNOTATIONS)
    cats = {c["id"]: c["name"] for c in labels["categories"]}
    assert [cats[i] for i in IDS] == ["person", "sports ball", "baseball bat"]
    images = sorted(labels["images"], key=lambda r: r["id"])
    assert len(images) == len({r["id"] for r in images}) == 5000
    with (SYSTEM / "comparision/results/s16-frames.csv").open(
        encoding="utf-8-sig"
    ) as f:
        shapes = {
            int(r["image_id"]): (int(r["H"]), int(r["W"])) for r in csv.DictReader(f)
        }
    assert list(shapes) == [i["id"] for i in images]
    groups = defaultdict(list)
    for r in images:
        groups[shapes[r["id"]]].append(r)

    def load(r):
        p = COCO / "val2017" / r["file_name"]
        raw = p.read_bytes()
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert frame.shape == (r["height"], r["width"], 3)
        rgb, geom = rect640_rgb(frame)
        import hashlib

        return rgb, dict(
            image_id=r["id"],
            geom=geom,
            hw=frame.shape[:2],
            sha256=hashlib.sha256(raw).hexdigest(),
        )

    all_data = {}
    with ThreadPoolExecutor(5) as pool:
        for (h, w), items in sorted(groups.items(), key=lambda x: -len(x[1])):
            target = CACHE / f"{h}x{w}.npy"
            pixels = np.lib.format.open_memmap(
                target, mode="w+", dtype=np.uint8, shape=(len(items), 3, h, w)
            )
            meta = []
            for j, (rgb, info) in enumerate(pool.map(load, items)):
                assert rgb.shape == (3, h, w)
                pixels[j] = rgb
                meta.append(info)
            pixels.flush()
            del pixels
            all_data[target.stem] = dict(samples=meta, hash=sha(target))
    write(
        IMAGES,
        dict(
            annotations=sha(ANNOTATIONS),
            camera=sha(SYSTEM / "run_single_view.py"),
            groups=all_data,
        ),
    )
    print(
        "Verified RGB",
        sum(len(v["samples"]) for v in all_data.values()),
        len(groups),
        "shapes",
        flush=True,
    )


def prepare_models():
    from adaptive.stream_decode import recover
    from final06.trim import trim
    from stepwise.calibration import LocalBank

    MODELS.mkdir(exist_ok=True)
    banks = {}
    for key, ref in read(PLAN)["models"].items():
        target = MODELS / key
        if not target.exists():
            with TemporaryDirectory(dir=WORK) as folder:
                reduced = Path(folder) / "one"
                if ref.get("package"):
                    path = ROOT / ref["package"]
                    if not path.exists() and path.name.startswith("c5"):
                        path = (
                            BASE
                            / "yolo_qat/excluded/two-backbones/models/runtime/models"
                            / path.name
                        )
                    assert (
                        sha(path) == ref["qms_sha256"]
                        and path.stat().st_size == ref["qms_bytes"]
                    )
                    reduced.mkdir()
                    for fn, data in recover(path.read_bytes()).items():
                        assert Path(fn).name == fn
                        (reduced / fn).write_bytes(data)
                else:
                    # The Backbone and Ball & Bat sweeps use some identical short IDs
                    # for different layers. Keep their banks in separate namespaces.
                    zone = (
                        "backbone" if key.split("_")[0].startswith("b") else "bbathead"
                    )
                    if zone not in banks:
                        banks[zone] = LocalBank()
                    bank = banks[zone]
                    for run in key.split("_"):
                        if run == "w8":
                            continue
                        root = {
                            "v": RUN / "stepwise",
                            "n": BASE / "neck_ap",
                            "d": BASE / "personhead_ap",
                            "b": BASE / f"{zone}_ap",
                        }[run[0]]
                        bank.store = root / "bank"
                        assert bank.info(run)["sha256"] == ref["bank_hashes"][run]
                        bank.data(run)
                    raw = Path(folder) / "full"
                    result = bank.export(key, raw)
                    assert result["bank_hashes"] == ref["bank_hashes"]
                    trim(raw, reduced)
                assert sha(reduced / "weights.bin") == ref["trimmed_sha256"], key
                reduced.rename(target)
        assert sha(target / "weights.bin") == ref["trimmed_sha256"]
        head = read(target / "index.json")
        assert (
            head["release_or_addon_sha256"] == SOURCE["s16"][1]
            and not head["allow_tail"]
        )
        assert head["payload_sha256"] == ref["trimmed_sha256"]
        assert list(head["region_policy"].values()) == key.split("_"), key
        print("Verified", key, flush=True)


if __name__ == "__main__":
    for action in sys.argv[1:]:
        {"plan": plan, "models": prepare_models, "inputs": inputs}[action]()
