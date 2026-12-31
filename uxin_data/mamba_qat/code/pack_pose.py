"""Package all 55 M04 policies with the project QMS codec and INT16 runtime."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import design as d
from design import WORK, read, sha, write

OUT = d.DEST / "models"
BLOBS = WORK / "qms"


def encode(names):
    from adaptive.stream_decode import recover
    from adaptive.stream_fit import read_model
    from final06.pose_bundle import pack_model

    BLOBS.mkdir(exist_ok=True)
    for n in names:
        folder = d.model_path(n)
        info = d.model_record(n)
        assert sha(folder / "weights.bin") == info["payload_sha256"]
        blob = BLOBS / (n + ".qms")
        if not blob.is_file():
            content, _ = pack_model(folder)
            with TemporaryDirectory(dir=BLOBS) as work:
                tmp = Path(work) / blob.name
                tmp.write_bytes(content)
                tmp.rename(blob)
        assert recover(blob.read_bytes()) == read_model(folder)
        write(
            blob.with_suffix(".json"),
            {"raw": info, "sha256": sha(blob), "qms_bytes": blob.stat().st_size},
        )
        print(n, blob.stat().st_size, flush=True)


def build():
    from final06.pose_bundle import fixture
    from final06.runtime import stage, verify_tree

    verify_tree(d.plan.DEPLOY)
    spec = read(d.plan.DEPLOY / "fixtures.json")
    assert spec["tag"] == "m04" and spec["input"] == [3, 256, 192]
    default = d.BASELINE if d.BASELINE in d.RUNS else d.RUNS[0]
    spec.update(default=default, profiles={}, files={}, modes={})
    files = {f.name: f.read_bytes() for f in d.plan.DEPLOY.glob("*.py")}
    rows = []
    for n in d.RUNS:
        rec = read(BLOBS / (n + ".json"))
        raw = rec["raw"]
        assert raw == d.model_record(n)
        assert sha(d.model_path(n) / "weights.bin") == raw["payload_sha256"]
        profile = fixture(d.model_path(n))
        spec["profiles"][n] = {"weight": n, **profile}
        blob = BLOBS / (n + ".qms")
        assert sha(blob) == rec["sha256"]
        spec["files"][n] = rec["sha256"]
        filename = f"models/{n}.qms"
        files[filename] = blob.read_bytes()
        scope, arm, seed = d.TRAIN.get(n, (None, None, ""))
        rows.append(
            {
                "profile": n,
                "scope": d.SCOPES.get(scope, "PTQ"),
                "method": d.ARMS.get(arm, "PTQ"),
                "seed": seed,
                "parent": d.KEY,
                "policy": raw["key"],
                "raw_bytes": raw["model_bytes"],
                "qms_bytes": rec["qms_bytes"],
                "weights": "runtime/" + filename,
                "sha256": rec["sha256"],
                "payload_sha256": raw["payload_sha256"],
            }
        )
        print("Fixture", n, flush=True)
    files["fixtures.json"] = json.dumps(spec, indent=2).encode()
    rom = OUT / "rom"
    rom.mkdir(exist_ok=True, parents=True)
    for file in ["layout.json", "m04-int16.bin"]:
        if not (rom / file).exists():
            (rom / file).write_bytes((d.plan.ROM / file).read_bytes())
        assert sha(rom / file) == sha(d.plan.ROM / file)
    checksum = stage(OUT / "runtime", files)
    d.table(OUT / "index.csv", rows)
    write(
        WORK / "bundled.json",
        {"manifest": checksum, "models": len(rows), "index": sha(OUT / "index.csv")},
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["encode"]:
        groups = sys.argv[2:] or ["ptq", "all"]
        encode(n for g in groups for n in d.cases(g))
    else:
        d.queue(__file__, WORK / "package-jobs", [WORK / "bundled.json"], build)
