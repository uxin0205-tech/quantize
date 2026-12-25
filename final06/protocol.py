"""Read-only check of the upstream 06 release and of the two archived source models."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT.parent / "system"
RUN = ROOT / "runs/final06"
PUB = ROOT / "release_final06"
OLD = ROOT / "release_adaptive"
COMMIT = "6080a77c2f968b1f9a680273a6b7e517f9627758"
ZONES = {
    "m04": ("backbone", "ss2d", "transformer", "readout"),
    "s16": ("backbone", "neck", "detect", "pose"),
}
BASE = "w8_w8_w8_w8"
ENV = {"m04": "mambapose", "s16": "yolo", "system": "mambapose"}
SOURCE = {
    "m04": (
        "mamba_part/results/mlp_margin-219.pt",
        "8d539131943953f46876c22c55cf67542aacf1445cd5809012baf71125f10cb5",
    ),
    "s16": (
        "yolo_part/p5_s16/actshape_p5_s16.pt",
        "dae2d4953b4fb42f15a4543c84c6e349eb11a31698c4a1dcabe9c91f4f4d0abd",
    ),
}
VIDEO = SYSTEM / "single_view_actshape_f2/data/20230908000001.MP4"
TRUTH = VIDEO.with_name(VIDEO.stem + "_results.json")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data, *, mutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    if path.exists() and not mutable:
        if json.loads(raw) != read(path):
            raise ValueError(("Inconsistent existing result", path))
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
        tmp = Path(f.name)
    try:
        if mutable:
            os.replace(tmp, path)
        else:
            path.hardlink_to(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def original(tag):
    return ROOT / "runs" / tag / "adaptive"


def check():
    git = ["git", "-C", str(SYSTEM)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError(("Different system revision", head))
    paths = (
        "mamba_part/joint4.py",
        "yolo_part/p5_s16/person.py",
        "yolo_part/p5_pose/sparse.py",
        "single_view_actshape_f2/main.py",
        "run_single_view.py",
        "optimized/frame/results/verification.json",
    )
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", *paths], check=True)
    d = read(SYSTEM / paths[-1])
    if (d["person_classes"], d["joint_group"], d["frames"], d["persons"]) != (
        1,
        4,
        294,
        1214,
    ) or d["workstation_b1_sha256"] != sha(TRUTH):
        raise ValueError("Mismatched 06 reference")
    data = {}
    for tag, (name, key) in SOURCE.items():
        old = read(original(tag) / "packed" / BASE / "index.json")
        if (
            key != sha(SYSTEM / name)
            or old["release_or_addon_sha256"] != key
            or tuple(old["region_policy"]) != ZONES[tag]
            or old["allow_tail"]
        ):
            raise ValueError(("Wrong quantization source", tag))
        data[tag] = {
            "source": name,
            "source_sha256": key,
            "w8_sha256": old["payload_sha256"],
            "regions": ZONES[tag],
        }
    if data["s16"]["source_sha256"] != d["s16_source"]:
        raise ValueError("S16 parent mismatch")
    return {
        "commit": head,
        "inputs": data,
        "schedule": [4, 4, 4, 4, 1],
        "persons": d["persons"],
        "sha256": {p: sha(SYSTEM / p) for p in paths},
        "rgb_video": sha(VIDEO),
        "reference": sha(TRUTH),
    }


def screen():
    """Keep the other three regions at W8. Selection sees only development scores."""
    origin = original("m04")
    w = read(origin / "dev" / (BASE + ".json"))
    columns = {}
    for bits in (3, 4):
        rows = {}
        for i, zone in enumerate(ZONES["m04"]):
            table = []
            for f in sorted((origin / "dev").glob("*.json")):
                key = f.stem.split("_")
                if len(key) != 4 or key.count("w8") != 3 or key[i] == "w8":
                    continue
                method = key[i]
                # This screen fixes the original group size. Keep post-optimisation
                # and signed-orientation variants for separate controlled tests.
                families = [
                    "w",
                    "c",
                    "lsq",
                    "sd",
                    "lssd",
                    "n",
                    "t",
                    "e",
                    "l",
                    "b",
                    "j",
                    "f",
                    "r",
                    "a",
                    "p",
                    "g",
                    "h",
                    "v",
                    "m",
                    "d",
                    "u",
                    "i",
                    "q",
                ]
                if method not in {s + str(bits) for s in families}:
                    continue
                v = read(f)
                if (
                    v["data"] != w["data"]
                    or v["saturations"]
                    or tuple(v["policy"].values()) != tuple(key)
                ):
                    raise ValueError(("Incompatible screen", method))
                table.append(
                    {
                        "name": method,
                        "dev_AP": v["metrics"]["AP"],
                        "bytes": v["model_bytes"],
                        "sha256": v["payload_sha256"],
                    }
                )
            if len(table) < 5:
                raise ValueError(("Not enough single-zone options", zone))
            rows[zone] = sorted(
                table, key=lambda r: (-r["dev_AP"], r["bytes"], r["name"])
            )
        columns[str(bits)] = rows
    selected = {
        k: "_".join([rows[z][0]["name"] for z in ZONES["m04"][:3]] + ["w8"])
        for k, rows in columns.items()
    }
    return {
        "W8_development": w["metrics"]["AP"],
        "data": w["data"],
        "rankings": columns,
        "nominations": selected,
        "readout": "w8",
    }


if __name__ == "__main__":
    write(RUN / "source.json", check())
    plan = screen()
    write(RUN / "m04/screen.json", plan)
    print(
        COMMIT,
        plan["nominations"],
        {k: [len(r) for r in t.values()] for k, t in plan["rankings"].items()},
    )
